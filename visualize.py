import torch
import matplotlib.pyplot as plt
from torchvision import datasets, transforms
from models.capsnet import CapsNet

device = "cuda" if torch.cuda.is_available() else "cpu"

# ======================
# LOAD MODEL
# ======================
model = CapsNet().to(device)
model.load_state_dict(torch.load("capsnet.pth", map_location=device))
model.eval()

# ======================
# LOAD DATA
# ======================
transform = transforms.ToTensor()
test_data = datasets.MNIST(
    root="data",
    train=False,
    download=True,
    transform=transform
)

# Ambil beberapa contoh
samples = [0, 1, 2]
images, labels = [], []

for i in samples:
    img, label = test_data[i]
    images.append(img)
    labels.append(label)

images = torch.stack(images).to(device)

# ======================
# INFERENCE (PENTING)
# ======================
with torch.no_grad():
    v, recon = model(images)

    # Probabilitas capsule
    probs = torch.norm(v, dim=-1)

    # Prediksi utama
    preds = probs.argmax(dim=1)

    # Top-3 prediksi
    topk_vals, topk_idx = torch.topk(probs, k=3, dim=1)

# ======================
# VISUALISASI
# ======================
fig, axes = plt.subplots(
    len(samples), 3,
    figsize=(12, 4 * len(samples))
)

if len(samples) == 1:
    axes = [axes]

for i in range(len(samples)):
    # ------------------
    # Gambar Asli
    # ------------------
    axes[i][0].imshow(images[i].cpu().squeeze(), cmap="gray")
    axes[i][0].set_title(f"Gambar Asli\nLabel: {labels[i]}", fontsize=11)
    axes[i][0].axis("off")

    # ------------------
    # Rekonstruksi + TOP-3
    # ------------------
    top_preds = ", ".join(
        [f"{idx.item()} ({val.item():.2f})"
         for idx, val in zip(topk_idx[i], topk_vals[i])]
    )

    axes[i][1].imshow(recon[i].cpu().squeeze(), cmap="gray")
    axes[i][1].set_title(
        f"Rekonstruksi CapsNet\nTop-3: {top_preds}",
        fontsize=11
    )
    axes[i][1].axis("off")

    # ------------------
    # Probabilitas Capsule
    # ------------------
    bars = axes[i][2].bar(
        range(10),
        probs[i].cpu().numpy()
    )

    # Highlight prediksi utama
    bars[topk_idx[i][0]].set_edgecolor("black")
    bars[topk_idx[i][0]].set_linewidth(2)

    axes[i][2].set_xticks(range(10))
    axes[i][2].set_ylim(0, 1)
    axes[i][2].set_title("Panjang Vektor Capsule\n(Probabilitas Kelas)")
    axes[i][2].set_xlabel("Digit")
    axes[i][2].set_ylabel("Probabilitas")

plt.suptitle(
    "Visualisasi Output Capsule Network (CapsNet)",
    fontsize=14,
    fontweight="bold"
)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()
