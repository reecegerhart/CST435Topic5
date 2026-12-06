"""Hand-written block vs torch.nn.TransformerEncoderLayer, matched initialization."""
import torch

from api.blocks import EncoderBlock
from api.models import EncoderClassifier
from api.parity import TorchRefClassifier, copy_block_to_torch, make_torch_layer


def test_block_matches_torch_layer():
    torch.manual_seed(1)
    d, h, f = 32, 4, 64
    mine = EncoderBlock(d, h, f).eval()
    ref = make_torch_layer(d, h, f).eval()
    copy_block_to_torch(mine, ref)
    x = torch.randn(5, 8, d)
    with torch.no_grad():
        assert torch.allclose(mine(x)[0], ref(x), atol=1e-5)


def test_full_classifier_matches_torch_reference():
    torch.manual_seed(2)
    mine = EncoderClassifier().eval()
    ref = TorchRefClassifier(mine, 32, 2, 64).eval()
    x = torch.randint(1, 6, (6, 8))
    with torch.no_grad():
        assert torch.allclose(mine(x)[0], ref(x), atol=1e-5)


def test_matched_init_gives_comparable_loss_after_training_steps():
    torch.manual_seed(3)
    from shared.data import generate_classification
    X, y = generate_classification(256, 8, 0)
    x, y = torch.from_numpy(X), torch.from_numpy(y)
    mine = EncoderClassifier()
    ref = TorchRefClassifier(mine, 32, 2, 64)
    losses = []
    for model, fwd in ((mine, lambda m: m(x)[0]), (ref, lambda m: m(x))):
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(15):
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(fwd(model), y)
            loss.backward()
            opt.step()
        losses.append(loss.item())
    assert abs(losses[0] - losses[1]) < 0.02
