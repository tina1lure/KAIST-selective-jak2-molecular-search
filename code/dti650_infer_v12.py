import os, numpy as np, torch, torch.nn as nn
from safetensors.torch import load_file
from transformers import AutoTokenizer, EsmModel

class BilinearDTI(nn.Module):
    def __init__(self, mol_dim=586, prot_dim=1760, rank=64, hidden=320):
        super().__init__()
        self.mol_net = nn.Sequential(nn.Linear(mol_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden), nn.Dropout(0.15), nn.Linear(hidden, rank))
        self.prot_net = nn.Sequential(nn.Dropout(0.15), nn.Linear(prot_dim, hidden), nn.SiLU(), nn.LayerNorm(hidden), nn.Dropout(0.25), nn.Linear(hidden, rank + 1))
    def forward(self, m_feat, p_feat):
        zm = self.mol_net(m_feat); zp = self.prot_net(p_feat)
        return (zm @ zp[:, :-1].T) + zp[:, -1:].T

class Protein650Helper:
    def __init__(self, artifact_dir, device):
        self.artifact_dir = str(artifact_dir); self.device = device
        pt = np.load(os.path.join(self.artifact_dir, "protein_transfer_650.npz"))
        self.mu35 = pt["mu35"]; self.N35 = pt["N35"]; self.mu650 = pt["mu650"]; self.N650 = pt["N650"]; self.inv_K = pt["inv_K"]
        sd = load_file(os.path.join(self.artifact_dir, "dti_5seed_v7.safetensors"))
        self.prot_mean = sd.pop("prot_mean").numpy(); self.desc_mean = sd.pop("desc_mean").numpy(); self.desc_std = sd.pop("desc_std").numpy()
        self.w_dti = 0.20; self.models = []
        for i in range(5):
            pref = f"m{i}."
            sub = {k[len(pref):]: v.float() for k, v in sd.items() if k.startswith(pref)}
            m = BilinearDTI(mol_dim=sub["mol_net.0.weight"].shape[1], prot_dim=sub["prot_net.1.weight"].shape[1]).to(device).eval()
            m.load_state_dict(sub); self.models.append(m)
        self._tok35 = self._mdl35 = self._tok650 = self._mdl650 = None; self._seq_cache = {}

    def _ensure_esms(self):
        if self._mdl35 is None:
            d35 = os.path.join(self.artifact_dir, "esm2_35m")
            self._tok35 = AutoTokenizer.from_pretrained(d35, local_files_only=True)
            self._mdl35 = EsmModel.from_pretrained(d35, local_files_only=True).float().to(self.device).eval()
        if self._mdl650 is None:
            d650 = os.path.join(self.artifact_dir, "esm2_650m")
            self._tok650 = AutoTokenizer.from_pretrained(d650, local_files_only=True)
            dtype = torch.float16 if str(self.device).startswith("cuda") else torch.float32
            self._mdl650 = EsmModel.from_pretrained(d650, local_files_only=True, torch_dtype=dtype).to(self.device).eval()

    @torch.no_grad()
    def encode_unseen_protein(self, seq: str):
        s = "".join(seq.upper().split())
        if s in self._seq_cache: return self._seq_cache[s]
        self._ensure_esms()
        def run_esm(tok, mdl):
            inp = tok(s, return_tensors="pt", truncation=True, max_length=2048).to(self.device)
            out = mdl(**inp, output_hidden_states=True)
            v_m = torch.stack(out.hidden_states[-4:], dim=0)[:, 0, 1:-1, :].float().mean(dim=0).mean(dim=0)
            return (v_m / v_m.norm().clamp(min=1e-8)).cpu().numpy()
        e35 = run_esm(self._tok35, self._mdl35); e650 = run_esm(self._tok650, self._mdl650)
        c35 = e35 - self.mu35; c35 /= max(float(np.linalg.norm(c35)), 1e-8)
        c650 = e650 - self.mu650; c650 /= max(float(np.linalg.norm(c650)), 1e-8)
        d35 = np.maximum(2.0 - 2.0 * (c35 @ self.N35.T), 0.0)
        d650 = np.maximum(2.0 - 2.0 * (c650 @ self.N650.T), 0.0)
        alpha = (0.55 * np.exp(-3.0 * d35) + 0.45 * np.exp(-2.8 * d650)).astype(np.float32) @ self.inv_K
        w_krr = ((1.0 - float(np.sum(alpha))) / 58.0) + alpha
        p_raw = np.concatenate([e35, e650], axis=0).astype(np.float32)
        p_c = p_raw - self.prot_mean
        p_t = torch.from_numpy((p_c / max(float(np.linalg.norm(p_c)), 1e-6))[None, :]).to(self.device)
        res = (w_krr.astype(np.float32), p_t); self._seq_cache[s] = res
        return res

    @torch.no_grad()
    def predict_dti_residuals(self, fp_512_log: np.ndarray, desc_raw: np.ndarray, p_t: torch.Tensor) -> np.ndarray:
        dn = ((desc_raw - self.desc_mean) / self.desc_std).clip(-10.0, 10.0).astype(np.float32)
        m_feat = torch.from_numpy(np.concatenate([fp_512_log, dn], axis=1)).to(self.device)
        out = np.zeros(len(fp_512_log), dtype=np.float32)
        for mdl in self.models: out += mdl(m_feat, p_t).squeeze(-1).float().cpu().numpy() / len(self.models)
        return out
