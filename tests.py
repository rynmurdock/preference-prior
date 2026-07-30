import torch

from config import config
from data import get_dataloader, get_dataset, get_demographic_vocab
from model import get_loss, get_model_and_tokenizer


def seed_everything(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_one_batch(model, demographic_vocab):
    dataset = get_dataset(
        config.data_path,
        image_processor=model.prior_pipe.image_processor,
        k=config.k,
        demographic_vocab=demographic_vocab,
    )
    raw_sample = dataset[0]

    dataloader, _ = get_dataloader(
        config.data_path,
        config.val_data_path,
        batch_size=config.batch_size,
        num_workers=0,
        image_processor=model.prior_pipe.image_processor,
        k=config.k,
        demographic_vocab=demographic_vocab,
    )
    batch = next(iter(dataloader))
    if batch is None:
        raise RuntimeError("Dataloader returned an empty batch")
    return raw_sample, batch


def check_batch(batch):
    expected_keys = {
        "sample_pixels",
        "sample_scores",
        "target_pixels",
        "target_scores",
        "sample_prompts",
        "input_prompts",
        "user_age_binned_ids",
        "user_gender_ids",
        "user_nationality_ids",
    }
    assert set(batch) == expected_keys, sorted(batch)

    batch_size, k = batch["sample_pixels"].shape[:2]
    assert batch["sample_scores"].shape == (batch_size, k)
    assert batch["target_pixels"].shape[0] == batch_size
    assert batch["target_scores"].shape == (batch_size, 1)
    assert len(batch["sample_prompts"]) == batch_size
    assert all(len(group) == k for group in batch["sample_prompts"])
    assert len(batch["input_prompts"]) == batch_size

    for key in ("user_age_binned_ids", "user_gender_ids", "user_nationality_ids"):
        assert batch[key].shape == (batch_size,)
        assert batch[key].dtype == torch.long
    print("Batch checks passed:")
    print(f"  sample_pixels: {batch['sample_pixels'].shape}")
    print(f"  sample_scores: {batch['sample_scores'].shape}")
    print(f"  target_pixels: {batch['target_pixels'].shape}")
    print(f"  target_scores: {batch['target_scores'].shape}")
    print(f"  sample_prompts: [{batch_size}][{k}]")
    print(f"  input_prompts: [{batch_size}]")


@torch.no_grad()
def check_prompt_encoding(model, text_encoder, batch):
    batch_size, k = batch["sample_pixels"].shape[:2]
    flat_sample_prompts = [
        prompt
        for prompt_group in batch["sample_prompts"]
        for prompt in prompt_group
    ]

    sample_tokens = model.prior_pipe.tokenizer(
        flat_sample_prompts,
        padding="max_length",
        truncation=True,
        max_length=model.prior_pipe.tokenizer.model_max_length,
        return_tensors="pt",
    ).to(config.device)
    input_tokens = model.prior_pipe.tokenizer(
        batch["input_prompts"],
        padding="max_length",
        truncation=True,
        max_length=model.prior_pipe.tokenizer.model_max_length,
        return_tensors="pt",
    ).to(config.device)

    sample_outputs = text_encoder(**sample_tokens)
    input_outputs = text_encoder(**input_tokens)

    assert sample_tokens.input_ids.shape == (
        batch_size * k,
        model.prior_pipe.tokenizer.model_max_length,
    )
    assert sample_outputs.text_embeds.shape == (batch_size * k, 1280)
    assert sample_outputs.text_embeds.view(batch_size, k, -1).shape == (
        batch_size,
        k,
        1280,
    )
    assert input_tokens.input_ids.shape == (
        batch_size,
        model.prior_pipe.tokenizer.model_max_length,
    )
    assert input_outputs.text_embeds.shape == (batch_size, 1280)

    print("Prompt encoding checks passed:")
    print(f"  historical input_ids: {sample_tokens.input_ids.shape}")
    print(f"  historical text_embeds: {sample_outputs.text_embeds.shape}")
    print(f"  input input_ids: {input_tokens.input_ids.shape}")
    print(f"  input text_embeds: {input_outputs.text_embeds.shape}")


@torch.no_grad()
def loss_for_prompts(
    model,
    image_encoder,
    text_encoder,
    batch,
    sample_prompts,
    input_prompts,
):
    # get_loss randomly samples noise and dropout masks, so reset its RNG state.
    seed_everything(1234)
    loss, logs = get_loss(
        model=model,
        input=batch["sample_pixels"].to(config.device),
        target=batch["target_pixels"].to(config.device),
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        scores=batch["sample_scores"].clone(),
        target_scores=batch["target_scores"].clone(),
        sample_prompts=sample_prompts,
        input_prompts=input_prompts,
        user_age_binned_ids=batch["user_age_binned_ids"],
        user_gender_ids=batch["user_gender_ids"],
        user_nationality_ids=batch["user_nationality_ids"],
    )
    return loss.detach(), logs


def check_historical_text_gradients(model, image_encoder, text_encoder, batch):
    # The text projection starts at zero, so loss comparison is intentionally not useful yet.
    model.zero_grad(set_to_none=True)
    seed_everything(1234)
    loss, logs = get_loss(
        model=model,
        input=batch["sample_pixels"].to(config.device),
        target=batch["target_pixels"].to(config.device),
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        scores=batch["sample_scores"].clone(),
        target_scores=batch["target_scores"].clone(),
        sample_prompts=batch["sample_prompts"],
        input_prompts=list(batch["input_prompts"]),
        user_age_binned_ids=batch["user_age_binned_ids"],
        user_gender_ids=batch["user_gender_ids"],
        user_nationality_ids=batch["user_nationality_ids"],
    )
    loss.backward()

    prior = getattr(model.prior, "_orig_mod", model.prior)
    projection = prior.history_text_proj[-1]
    gradient = projection.weight.grad
    if gradient is None or not torch.count_nonzero(gradient):
        raise AssertionError(
            "Historical text projection received no gradient. Check the "
            "history_text_embeds argument and gated fusion in PriorTransformer.forward()."
        )

    print("Historical text fusion gradient check:")
    print(f"  loss: {loss.item():.6f} {logs}")
    print(f"  projection gradient norm: {gradient.norm().item():.6e}")
    print("  PASS: zero-initialized history_text_proj is connected to the loss.")


def check_demographic_gradients(model, image_encoder, text_encoder, batch):
    # The final projection starts at zero, so verify trainability via gradients.
    model.zero_grad(set_to_none=True)
    seed_everything(1234)
    loss, logs = get_loss(
        model=model,
        input=batch["sample_pixels"].to(config.device),
        target=batch["target_pixels"].to(config.device),
        image_encoder=image_encoder,
        text_encoder=text_encoder,
        scores=batch["sample_scores"].clone(),
        target_scores=batch["target_scores"].clone(),
        sample_prompts=batch["sample_prompts"],
        input_prompts=list(batch["input_prompts"]),
        user_age_binned_ids=batch["user_age_binned_ids"],
        user_gender_ids=batch["user_gender_ids"],
        user_nationality_ids=batch["user_nationality_ids"],
    )
    loss.backward()

    prior = getattr(model.prior, "_orig_mod", model.prior)
    projection = prior.demographic_encoder.proj[-1]
    gradient = projection.weight.grad
    if gradient is None or not torch.count_nonzero(gradient):
        raise AssertionError(
            "Demographic projection received no gradient. Check demographic token "
            "insertion and its RoPE score prefix."
        )

    print("Demographic conditioning gradient check:")
    print(f"  loss: {loss.item():.6f} {logs}")
    print(f"  projection gradient norm: {gradient.norm().item():.6e}")
    print("  PASS: zero-initialized demographic projection is connected to the loss.")

def check_input_prompt_conditioning(model, image_encoder, text_encoder, batch):
    real_loss, real_logs = loss_for_prompts(
        model,
        image_encoder,
        text_encoder,
        batch,
        batch["sample_prompts"],
        list(batch["input_prompts"]),
    )
    blank_input_prompts = ["" for _ in batch["input_prompts"]]
    blank_loss, blank_logs = loss_for_prompts(
        model,
        image_encoder,
        text_encoder,
        batch,
        batch["sample_prompts"],
        blank_input_prompts,
    )

    print("Input prompt conditioning check:")
    print(f"  real-prompt loss:  {real_loss.item():.6f} {real_logs}")
    print(f"  blank-prompt loss: {blank_loss.item():.6f} {blank_logs}")

    if torch.allclose(real_loss, blank_loss):
        raise AssertionError(
            "Input prompts do not affect get_loss(). "
            "Thread input_prompt_embeds through encoder_hidden_states."
        )

    print("  PASS: changing input prompts changes the loss.")


def main():
    seed_everything(config.seed)
    demographic_vocab = get_demographic_vocab(config.data_path)
    model, image_encoder, text_encoder = get_model_and_tokenizer(
        config.model_path,
        config.device,
        config.dtype,
        demographic_vocab=demographic_vocab,
    )
    model.eval()

    raw_sample, batch = get_one_batch(model, demographic_vocab)
    check_batch(batch)
    print(f"Raw sample fields: {sorted(raw_sample)}")
    check_prompt_encoding(model, text_encoder, batch)
    check_historical_text_gradients(model, image_encoder, text_encoder, batch)
    check_demographic_gradients(model, image_encoder, text_encoder, batch)
    check_input_prompt_conditioning(model, image_encoder, text_encoder, batch)


if __name__ == "__main__":
    main()
