
import torch
import logging
from diffusers import DiffusionPipeline
from config import config
from prior.pipeline_kandinsky_prior import KandinskyPriorPipeline
from prior.prior_transformer import PriorTransformer

def get_loss(model, 
             input, 
             target, 
             image_encoder, 
             text_encoder, 
             scores, 
             target_scores, 
             sample_prompts, 
             input_prompts, 
             user_age_binned_ids,
             user_gender_ids,
             user_nationality_ids,
             **kwargs):
    
    with torch.no_grad():
        assert len(input.shape) == 5 # [batch, s, c, w, h]
        cuts = config.number_k_clip_embed
        assert cuts < config.k * config.batch_size
        assert input.shape[0] * input.shape[1] % cuts == 0, 'batch size * `k` preferred embeds must be divisible by cuts'
        input = input.view(cuts, -1, 3, target.shape[-2], target.shape[-1])

        full_seq = []
        for b in input:
            # in our case, tokenizer is a clip embedding model
            input = image_encoder(b)['image_embeds']
            full_seq.append(input)
        input = torch.stack(full_seq)
        input = input.view(-1, config.k, input.shape[-1])

        ## Prompt condidtioning
        flat_sample_prompts = [
            prompt
            for prompt_group in sample_prompts
            for prompt in prompt_group
        ]

        sample_prompt_tokens = model.prior_pipe.tokenizer(
            flat_sample_prompts,
            padding="max_length", # To get consistent token lens of 77
            truncation=True,
            max_length=model.prior_pipe.tokenizer.model_max_length,
            return_tensors="pt").to(input.device)
        
        sample_prompt_embeds = text_encoder(**sample_prompt_tokens).text_embeds.view(input.shape[0], input.shape[1], -1)

        assert input.shape == sample_prompt_embeds.shape
        # rng drop out embeddings in sequence (so we can have <k embeddings at inference)
        drop_mask = torch.rand((input.shape[0], input.shape[1])) < .3

        # TODO we ought to attention mask & pad to largest
        input[drop_mask] = 0
        scores[drop_mask] = 0
        sample_prompt_embeds[drop_mask] = 0

        target = image_encoder(target)['image_embeds']
        target_prompt_tokens = model.prior_pipe.tokenizer(
            input_prompts,
            padding="max_length", # To get consistent token lens of 77
            truncation=True,
            max_length=model.prior_pipe.tokenizer.model_max_length,
            return_tensors="pt").to(input.device)
        input_prompt_embeds = text_encoder(**target_prompt_tokens).text_embeds.unsqueeze(1)
        
        assert len(input.shape) == 3 # [batch, sequence, inner]


        latent = torch.randn(input.shape[0], input.shape[-1], device=input.device)
        if config.do_diffusion:
            ts = torch.randint(0, 1000, (latent.shape[0],)).to(input.device)

            # drop for cfg at some probability
            score_drop_mask = torch.rand(latent.shape[0]) < .2
            text_drop_mask = torch.rand(latent.shape[0]) < .2

            sample_prompt_embeds[text_drop_mask] = 0
            input_prompt_embeds[text_drop_mask] = 0
            
            scores[score_drop_mask] = 0
            target_scores[score_drop_mask] = 0
            latent = model.prior_pipe.scheduler.add_noise(target, 
                                                          noise=latent, timesteps=ts)

    user_age_binned_ids = user_age_binned_ids.to(input.device)
    user_gender_ids = user_gender_ids.to(input.device)
    user_nationality_ids = user_nationality_ids.to(input.device)
    
    with torch.autocast(device_type='cuda', enabled=True, dtype=config.dtype):
        output = model(latent, input, 
                       history_text_embeds=sample_prompt_embeds,
                       scores=scores, 
                       encoder_hidden_states=input_prompt_embeds,
                       target_scores=target_scores,
                       timesteps=ts if config.do_diffusion else None,
                       user_age_binned_ids=user_age_binned_ids,
                       user_gender_ids=user_gender_ids,
                       user_nationality_ids=user_nationality_ids,
                       ).predicted_image_embedding

    output = output.to(torch.float32)
    target = target.to(torch.float32)
    mse_loss = torch.nn.functional.mse_loss(target, output).mean()
    
    assert len(target.shape) == 2 and len(output.shape) == 2
    if config.do_diffusion:
        cosine_loss = torch.zeros_like(mse_loss)        
    else:
        cosine_loss = 1 - torch.nn.functional.cosine_similarity(output, target).mean()
    
    # # # take advantage of negatives but deal with cases where plausibly they aren't negatives
    # output = torch.nn.functional.normalize(output.view(-1, output.shape[-1]))
    # target = torch.nn.functional.normalize(target.view(-1, output.shape[-1]))
    # logits = output @ target.T
    # labels = torch.arange(len(target)).to(logits.device)
    # # each group is a positive sample to itself and a negative to all others
    # cls_loss = torch.nn.functional.cross_entropy(logits, labels, reduction='mean')

    loss =  mse_loss + config.cosine_loss_weight * cosine_loss

    logging_dict = {'mse_loss': mse_loss.item(), 
                    'cosine_loss': cosine_loss.item()}
    return loss, logging_dict


class Zoo(torch.nn.Module):
    def __init__(self, prior, prior_pipe, kandinsky_pipe=None, k=None) -> None:
        super().__init__()
        self.prior = prior
        self.prior_pipe = prior_pipe
        self.kandinsky_pipe = kandinsky_pipe
        self.pre_prior_transformer = None 
        self.k = k

        # NOTE we may get better perf from freezing our prior 
        #     and only training a transformer adapter?

    def forward(self, latent, input, **kwargs):
        latent = latent.to('cuda')
        input = input.to('cuda')
        pred = self.prior(latent, input, 
                          history_text_embeds=kwargs['history_text_embeds'],
                          scores=kwargs['scores'],
                          encoder_hidden_states=kwargs['encoder_hidden_states'],
                          target_scores=kwargs.get('target_scores'),
                          timesteps=kwargs.get('timesteps'),
                          user_age_binned_ids=kwargs.get('user_age_binned_ids'),
                          user_gender_ids=kwargs.get('user_gender_ids'),
                          user_nationality_ids=kwargs.get('user_nationality_ids'),
                          )
        return pred
    
    @torch.no_grad()
    def do_qual_val(self, images, scores=None, path=None, 
                    prior_guidance_scale=3,
                    decoder_guidance_scale=3,
                    negative_by_options=False,
                    ):
        generator = torch.Generator(device="cpu").manual_seed(787)
        # NOTE if you use diffusion at some point, could set seed.
        image_embeds, negative_image_embeds = self.prior_pipe(prompt=images, 
                                                              scores=scores,
                                                              k=self.k,
                                                              guidance_scale=prior_guidance_scale,
                                                              negative_by_options=negative_by_options,
                                                              ).to_tuple()
        images = self.kandinsky_pipe(
            num_inference_steps=50,
            image_embeds=image_embeds,
            negative_image_embeds=negative_image_embeds,
            guidance_scale=decoder_guidance_scale,
            generator=generator
        ).images
        images[0].save('latest_val.png' if path is None else path)
        return images
    
    @torch.no_grad()
    def do_quant_val(self, val_dataloader):
        losses = []
        for batch_idx, batch in enumerate(val_dataloader):
            if batch is None:
                continue
            
            
            loss, loss_logging_dict = get_loss(
                model=self,
                input=batch["sample_pixels"].to(config.device),
                target=batch["target_pixels"].to(config.device), 
                image_encoder=self.prior_pipe.image_encoder,
                text_encoder=self.prior_pipe.text_encoder,
                scores=batch["sample_scores"], 
                target_scores=batch["target_scores"],
                sample_prompts=batch["sample_prompts"],
                input_prompts=batch["input_prompts"],
                user_age_binned_ids=batch["user_age_binned_ids"],
                user_gender_ids=batch["user_gender_ids"],
                user_nationality_ids=batch["user_nationality_ids"],
                    )
            losses.append(loss.item())
        return sum(losses) / len(losses)
    
def get_model_and_tokenizer(path,  device, dtype, demographic_vocab=None, compile=None):
    demographic_config = {
        "num_age_binned_categories": len(demographic_vocab["age_binned"]),
        "num_gender_categories": len(demographic_vocab["gender"]),
        "num_nationality_categories": len(demographic_vocab["nationality"])
    }
    if path:
        prior = PriorTransformer.from_pretrained(path, subfolder='prior' if 'kandinsky-community' in path else None,
                                                 do_diffusion=config.do_diffusion, 
                                                 low_cpu_mem_usage=False,
                                                 **demographic_config
                                                 )
        if path == "kandinsky-community/kandinsky-2-2-prior":
            prior.demographic_encoder.reset_parameters()
    else:
        prior = PriorTransformer(do_diffusion=config.do_diffusion, **demographic_config)
    prior = prior.to(device)

    if compile is not None:
        config.do_compile = compile
    if config.do_compile:
        prior = torch.compile(prior)
    
    pipe_prior = KandinskyPriorPipeline.from_pretrained("kandinsky-community/kandinsky-2-2-prior", 
                                                        prior=prior, do_diffusion=config.do_diffusion).to(device)
    pipe_prior.image_encoder = pipe_prior.image_encoder.to(device, dtype)
    pipe_prior.text_encoder = pipe_prior.text_encoder.to(device, dtype)
    # Note: don't set the prior to `dtype`` as it may be half precision, 
    #     and we're training with mixed precision
    #     so we need to keep our full-precision weight for trained params
    kandinsky_pipe = DiffusionPipeline.from_pretrained("kandinsky-community/kandinsky-2-2-decoder").to("cpu", dtype)
    model = Zoo(prior, pipe_prior, kandinsky_pipe, config.k).to(device)
    model.k = config.k

    return model, model.prior_pipe.image_encoder, model.prior_pipe.text_encoder

def get_optimizer_and_lr_sched(params, lr):
    logging.info(f'Training: {params}')
    optimizer = torch.optim.AdamW(params, lr=lr, foreach=False)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=300)
    return optimizer, scheduler
