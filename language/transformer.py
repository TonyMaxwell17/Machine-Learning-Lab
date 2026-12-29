import os


import torch
from torch import nn


# ================= 超参数配置 =================
VOCAB_SIZE = 50257
EOS_TOKEN_ID = 50256

D_MODEL = 512
NHEAD = 8
NUM_LAYERS = 4
SEQ_LENGTH = 128
BATCH_SIZE = 64
LEARNING_RATE = 3e-4

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

TEXT_FILE = "tiny.txt"
MODEL_FILE = "transformer_model_test.pt"
LOSS_PLOT_FILE = "assets/loss_curve.png"
TENSORBOARD_LOG_DIR = "runs/transformer"


# ================= 数据准备 =================
def load_tokens():
    import tiktoken
    global encoder, tokens
    encoder = tiktoken.get_encoding("gpt2")
    with open(TEXT_FILE, encoding="utf8") as file:
        tokens = encoder.encode(file.read())
    if len(tokens) < 2 * SEQ_LENGTH + 1:
        raise ValueError("Supply at least 257 GPT-2 tokens in tiny.txt")


def get_batch():
    """随机获取一个 Encoder-Decoder 训练批次。"""
    max_start = len(tokens) - SEQ_LENGTH * 2
    indices = torch.randint(0, max_start, (BATCH_SIZE,))

    src_list = []
    tgt_list = []

    for index in indices.tolist():
        chunk = tokens[index:index + SEQ_LENGTH * 2]

        src_list.append(
            torch.tensor(chunk[:SEQ_LENGTH], dtype=torch.long)
        )
        tgt_list.append(
            torch.tensor(chunk[SEQ_LENGTH:], dtype=torch.long)
        )

    src = torch.stack(src_list).to(DEVICE)
    tgt_out = torch.stack(tgt_list).to(DEVICE)

    # Decoder 输入右移一位：第一个 token 使用 EOS。
    tgt_in = torch.full_like(tgt_out, EOS_TOKEN_ID)
    tgt_in[:, 1:] = tgt_out[:, :-1]

    return src, tgt_in, tgt_out


# ================= 模型定义 =================
class TransformerEncDec(nn.Module):
    def __init__(self):
        super().__init__()

        self.embed_src = nn.Embedding(VOCAB_SIZE, D_MODEL)
        self.embed_tgt = nn.Embedding(VOCAB_SIZE, D_MODEL)

        self.pos_src = nn.Embedding(SEQ_LENGTH, D_MODEL)
        self.pos_tgt = nn.Embedding(SEQ_LENGTH, D_MODEL)

        self.tf = nn.Transformer(
            d_model=D_MODEL,
            nhead=NHEAD,
            num_encoder_layers=NUM_LAYERS,
            num_decoder_layers=NUM_LAYERS,
            dim_feedforward=D_MODEL * 4,
            dropout=0.1,
            batch_first=True,
        )

        self.ln_f = nn.LayerNorm(D_MODEL)
        self.head = nn.Linear(D_MODEL, VOCAB_SIZE)

    def forward(self, src, tgt):
        batch_size, src_length = src.shape
        _, tgt_length = tgt.shape

        src_pos = torch.arange(src_length, device=src.device)
        tgt_pos = torch.arange(tgt_length, device=tgt.device)

        src_pos = src_pos.unsqueeze(0).expand(batch_size, src_length)
        tgt_pos = tgt_pos.unsqueeze(0).expand(batch_size, tgt_length)

        src_embedding = self.embed_src(src) + self.pos_src(src_pos)
        tgt_embedding = self.embed_tgt(tgt) + self.pos_tgt(tgt_pos)

        # 防止 Decoder 在训练时看到未来 token。
        tgt_mask = self.tf.generate_square_subsequent_mask(
            tgt_length,
            device=tgt.device,
        )

        output = self.tf(
            src=src_embedding,
            tgt=tgt_embedding,
            tgt_mask=tgt_mask,
        )

        output = self.ln_f(output)
        return self.head(output)


# ================= Loss 曲线 =================
def save_loss_curve(loss_history):
    """保存损失下降曲线到图片。"""
    if not loss_history:
        return

    import matplotlib.pyplot as plt
    os.makedirs("assets", exist_ok=True)
    plt.figure(figsize=(10, 6))
    plt.plot(loss_history, linewidth=1.5, label="Training Loss")
    plt.xlabel("Training Step")
    plt.ylabel("Cross Entropy Loss")
    plt.title("Transformer Training Loss Curve")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(LOSS_PLOT_FILE, dpi=300)
    plt.close()

    print(f"Loss 曲线已保存到：{LOSS_PLOT_FILE}")


# ================= 训练与断点续训 =================
def train_from_checkpoint(model_path, num_steps):
    model = TransformerEncDec().to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)

    start_step = 0
    loss_history = []

    if os.path.exists(model_path):
        checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)

        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])

        start_step = checkpoint.get("step", 0)
        loss_history = checkpoint.get("loss_history", [])

        print(f"已加载模型：{model_path}")
        print(f"从第 {start_step} 步继续训练。")
    else:
        print("未找到旧模型，将从头开始训练。")

    # TensorBoard 日志会写入 runs/transformer 文件夹。
    from torch.utils.tensorboard import SummaryWriter
    writer = SummaryWriter(TENSORBOARD_LOG_DIR)
    model.train()

    try:
        for step in range(start_step, start_step + num_steps):
            src, tgt_in, tgt_out = get_batch()

            logits = model(src, tgt_in)

            loss = nn.functional.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                tgt_out.reshape(-1),
            )

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            loss_value = loss.item()
            loss_history.append(loss_value)

            # 记录到 TensorBoard。
            writer.add_scalar("Loss/train", loss_value, step + 1)

            print(f"Step {step + 1} | Loss: {loss_value:.4f}")

    finally:
        writer.close()

    # 保存模型、优化器、训练步数和完整 loss 历史。
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "step": start_step + num_steps,
            "loss_history": loss_history,
        },
        model_path,
    )

    print(f"模型已保存到：{model_path}")

    # 生成并保存损失曲线图片。
    save_loss_curve(loss_history)


# ================= 文本生成 =================
@torch.no_grad()
def generate_text(model, prompt="", max_new_tokens=200):
    model.eval()

    prompt_tokens = encoder.encode(prompt)

    if prompt_tokens:
        src = torch.tensor(
            prompt_tokens[-SEQ_LENGTH:],
            dtype=torch.long,
            device=DEVICE,
        ).unsqueeze(0)
    else:
        src = torch.full(
            (1, 1),
            EOS_TOKEN_ID,
            dtype=torch.long,
            device=DEVICE,
        )

    tgt = torch.full_like(src[:, :1], EOS_TOKEN_ID)
    generated_tokens = []

    print("\n正在生成：")

    for _ in range(max_new_tokens):
        tgt_input = tgt[:, -SEQ_LENGTH:]

        logits = model(src, tgt_input)[:, -1, :]
        probabilities = torch.softmax(logits, dim=-1)

        next_token = torch.multinomial(probabilities, num_samples=1)
        token_id = next_token.item()

        if token_id == EOS_TOKEN_ID:
            break

        generated_tokens.append(token_id)
        tgt = torch.cat((tgt, next_token), dim=1)

        print(encoder.decode([token_id]), end="", flush=True)

    print()
    return prompt + encoder.decode(generated_tokens)


def chat(model_path):
    if not os.path.exists(model_path):
        print(f"找不到模型文件：{model_path}")
        return

    model = TransformerEncDec().to(DEVICE)
    checkpoint = torch.load(model_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(checkpoint["model"])

    prompt = input("请输入提示词：")
    generate_text(model, prompt)


# ================= 程序入口 =================
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true")
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        DEVICE = torch.device("cpu")
        VOCAB_SIZE, EOS_TOKEN_ID, D_MODEL = 64, 63, 32
        NHEAD, NUM_LAYERS, SEQ_LENGTH, BATCH_SIZE = 4, 1, 8, 2
        tokens = list(range(48))
        model = TransformerEncDec()
        src, dec, labels = get_batch()
        assert torch.equal(dec[:, 1:], labels[:, :-1])
        loss = nn.functional.cross_entropy(model(src, dec).transpose(1, 2), labels)
        loss.backward()
        assert torch.isfinite(loss)
        print("Transformer forward and backward passed")
    elif args.generate:
        import tiktoken
        encoder = tiktoken.get_encoding("gpt2")
        chat(MODEL_FILE)
    else:
        load_tokens()
        train_from_checkpoint(MODEL_FILE, num_steps=args.steps)
