"""Time one FNO training step (batch 16) for a few sizes. Run on the machine that will do the sweep."""
import sys, time, os, torch, numpy as np
sys.path.insert(0, os.path.dirname(__file__))
torch.set_num_threads(1)
from neuralop.models import FNO
x = torch.randn(16, 4, 16, 64); y = torch.randn(16, 1, 16, 64)
for h in [28, 40]:
    torch.manual_seed(0)
    m = FNO(n_modes=(8, 18), in_channels=4, out_channels=1, hidden_channels=h, n_layers=4, domain_padding=[0.25, 0.0])
    opt = torch.optim.Adam(m.parameters(), 1e-3)
    for it in range(25):
        if it == 5: t0 = time.time()
        opt.zero_grad(); loss = ((m(x) - y) ** 2).mean(); loss.backward(); opt.step()
    print("hidden", h, "params", sum(p.numel() for p in m.parameters()), "ms/step %.0f" % ((time.time() - t0) / 20 * 1000), flush=True)
