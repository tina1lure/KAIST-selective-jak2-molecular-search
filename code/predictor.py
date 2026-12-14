"""Offline Multi-Modal Ensemble Predictor v21:
- New-Ligand: 34-model ensemble (0.08 * base-13 + 0.92 * Mega-21 [9 HV5 + 5 HV6 + 7 GINE]).
- New-Protein: 0.5 * Z-Score KRR (mix g=3.0 r=0.5) + 0.5 * SVD-16 KRR (rbf g=2.2 r=0.5).
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from mega_infer_v9 import MegaGraphEnsemble
from transformers import AutoTokenizer, EsmModel

from mol_features import FP_DIM, DESC_DIM, TOTAL_DIM, featurize_batch
from mol_graph import smiles_to_graph, collate_graphs
from models import MultiTaskResNetMLP, DMPNN

AA_ORDER = 'ACDEFGHIKLMNPQRSTVWY'
AA_IDX = {a: i for i, a in enumerate(AA_ORDER)}

def seq_3mer_vec(seq: str) -> np.ndarray:
    v = np.zeros(8000, dtype=np.float32)
    for i in range(len(seq) - 2):
        a, b, c = AA_IDX.get(seq[i]), AA_IDX.get(seq[i+1]), AA_IDX.get(seq[i+2])
        if a is not None and b is not None and c is not None:
            v[a * 400 + b * 20 + c] += 1.0
    nrm = float(np.linalg.norm(v))
    if nrm > 0:
        v /= nrm
    return v


class Predictor:
    def load(self, artifact_dir, device):
        self.artifact_dir = Path(artifact_dir)
        dev_str = str(device) if device else 'cpu'
        if dev_str.startswith('cuda') and not torch.cuda.is_available():
            dev_str = 'cpu'
        self.device = torch.device(dev_str)

        cfg = json.loads((self.artifact_dir / 'predictor_config.json').read_text(encoding='utf-8'))
        self.cfg = cfg
        self.targets: list[str] = cfg['targets']
        self.sequences: list[str] = [''.join(s.upper().split()) for s in cfg['sequences']]
        self.seq_to_idx = {s: i for i, s in enumerate(self.sequences)}

        self.mlp_models = []
        for entry in cfg.get('mlp_models', []):
            mcfg = json.loads((self.artifact_dir / entry['meta']).read_text(encoding='utf-8'))
            m = MultiTaskResNetMLP(
                in_dim=mcfg['in_dim'], out_dim=mcfg['out_dim'],
                hidden=mcfg['hidden'], n_blocks=mcfg['blocks'], dropout=0.0,
            )
            sd = load_file(str(self.artifact_dir / entry['weights']))
            m.load_state_dict({k: v.float() for k, v in sd.items()})
            m.to(self.device).eval()
            self.mlp_models.append((
                m, float(entry['weight']),
                np.array(mcfg['desc_mean'], dtype=np.float32),
                np.array(mcfg['desc_std'], dtype=np.float32),
                np.array(mcfg['y_mean'], dtype=np.float32),
                np.array(mcfg['y_std'], dtype=np.float32),
            ))

        self.gnn_models = []
        for entry in cfg.get('gnn_models', []):
            mcfg = json.loads((self.artifact_dir / entry['meta']).read_text(encoding='utf-8'))
            m = DMPNN(
                atom_dim=mcfg['atom_dim'], bond_dim=mcfg['bond_dim'], desc_dim=mcfg['desc_dim'],
                hidden=mcfg['hidden'], depth=mcfg['depth'], out_dim=mcfg['out_dim'], dropout=0.0,
            )
            sd = load_file(str(self.artifact_dir / entry['weights']))
            m.load_state_dict({k: v.float() for k, v in sd.items()})
            m.to(self.device).eval()
            self.gnn_models.append((
                m, float(entry['weight']),
                np.array(mcfg['desc_mean'], dtype=np.float32),
                np.array(mcfg['desc_std'], dtype=np.float32),
                np.array(mcfg['y_mean'], dtype=np.float32),
                np.array(mcfg['y_std'], dtype=np.float32),
            ))

        pt = np.load(self.artifact_dir / 'protein_transfer_v21.npz')
        self.pt_weights = pt['weights'].astype(np.float32)
        self.gs_mix = pt['gs_mix'].astype(np.float32)
        self.gs_rbf = pt['gs_rbf'].astype(np.float32)
        self.inv_mix = pt['inv_mix'].astype(np.float32)
        self.inv_rbf = pt['inv_rbf'].astype(np.float32)
        self.col_mu = pt['col_mu'].astype(np.float32)
        self.col_std = pt['col_std'].astype(np.float32)
        self.evecs16 = pt['evecs16'].astype(np.float32)
        self.pt_means = {k: pt[f'{k}_mean'].astype(np.float32) for k in ('e35_4', 'e150_4', 'e650_4', 'e3mer')}
        self.pt_norms = {k: pt[f'{k}_norm'].astype(np.float32) for k in ('e35_4', 'e150_4', 'e650_4', 'e3mer')}

        self._esm_cache = {}
        self.mega_ens = MegaGraphEnsemble(self.artifact_dir, self.device)
        self._mol_cache: dict[str, np.ndarray] = {}
        self._mol_std_cache: dict[str, np.ndarray] = {}
        self._prot_cache: dict[str, tuple] = {}

    def _embed_esm(self, key: str, dirname: str, seq: str) -> np.ndarray:
        if key not in self._esm_cache:
            mdir = str(self.artifact_dir / dirname)
            tok = AutoTokenizer.from_pretrained(mdir, local_files_only=True)
            mdl = EsmModel.from_pretrained(mdir, local_files_only=True).float().to(self.device).eval()
            self._esm_cache[key] = (tok, mdl)
        tok, mdl = self._esm_cache[key]
        with torch.no_grad():
            inputs = tok(seq, return_tensors='pt', truncation=True, max_length=2048).to(self.device)
            out = mdl(**inputs, output_hidden_states=True)
            hs = torch.stack(out.hidden_states[-4:], dim=0)[:, 0, 1:-1, :].float()
            v_mean4 = hs.mean(dim=0).mean(dim=0)
            v_mean4 = v_mean4 / v_mean4.norm().clamp(min=1e-8)
            return v_mean4.cpu().numpy().astype(np.float32)

    def _protein_params(self, seq: str):
        s = ''.join(seq.upper().split())
        if s in self._prot_cache:
            return self._prot_cache[s]
        if s in self.seq_to_idx:
            w = np.zeros(len(self.sequences), dtype=np.float32)
            w[self.seq_to_idx[s]] = 1.0
            res = ("known", w)
            self._prot_cache[s] = res
            return res

        vecs = {
            'e35_4': self._embed_esm('e35_4', 'esm2_35m', s),
            'e150_4': self._embed_esm('e150_4', 'esm2_150m', s),
            'e650_4': self._embed_esm('e650_4', 'esm2_650m', s),
            'e3mer': seq_3mer_vec(s),
        }
        n = len(self.sequences)
        k_mix = np.zeros(n, dtype=np.float32)
        k_rbf = np.zeros(n, dtype=np.float32)
        for key, wt, gm, gr in zip(('e35_4', 'e150_4', 'e650_4', 'e3mer'), self.pt_weights, self.gs_mix, self.gs_rbf):
            c = vecs[key] - self.pt_means[key]
            c = c / max(float(np.linalg.norm(c)), 1e-8)
            d2 = np.maximum(2.0 - 2.0 * (c @ self.pt_norms[key].T), 0.0)
            dist = np.sqrt(d2 + 1e-12)
            k_mix += float(wt) * (0.5 * np.exp(-float(gm) * d2) + 0.5 * np.exp(-float(gm) * dist)).astype(np.float32)
            k_rbf += float(wt) * np.exp(-float(gr) * d2).astype(np.float32)

        alpha_z = k_mix @ self.inv_mix
        cmu_hat = float(np.dot(alpha_z, self.col_mu))
        cstd_mean = float(np.mean(self.col_std))
        cstd_hat = cstd_mean + float(np.dot(alpha_z, self.col_std - cstd_mean))

        alpha_r = k_rbf @ self.inv_rbf
        alpha_svd = self.evecs16 @ (self.evecs16.T @ alpha_r)
        res = ("unseen", alpha_z, cmu_hat, cstd_hat, alpha_svd)
        self._prot_cache[s] = res
        return res

    def predict_58_with_std(self, smiles_list: list[str], use_gnn: bool = True, use_mega: bool = False) -> tuple[np.ndarray, np.ndarray]:
        pending = list(dict.fromkeys(s for s in smiles_list if s not in self._mol_cache))
        if pending:
            batch_sz = 512
            for start in range(0, len(pending), batch_sz):
                chunk = pending[start:start + batch_sz]
                feats = featurize_batch(chunk)
                desc_raw = feats[:, FP_DIM:]

                preds_list, weights_list = [], []
                with torch.no_grad():
                    for m, w, d_mean, d_std, y_mean, y_std in self.mlp_models:
                        x = feats.copy()
                        x[:, FP_DIM:] = np.clip((desc_raw - d_mean) / d_std, -10.0, 10.0)
                        xt = torch.from_numpy(x).to(self.device)
                        out = m(xt).float().cpu().numpy() * y_std + y_mean
                        preds_list.append(out)
                        weights_list.append(w)

                    if use_gnn and self.gnn_models:
                        graphs = [smiles_to_graph(s) for s in chunk]
                        af, bf, src, dst, rev, mol_idx, nm = collate_graphs(graphs)
                        af = af.to(self.device); bf = bf.to(self.device)
                        src = src.to(self.device); dst = dst.to(self.device)
                        rev = rev.to(self.device); mol_idx = mol_idx.to(self.device)
                        for m, w, d_mean, d_std, y_mean, y_std in self.gnn_models:
                            db = torch.from_numpy(np.clip((desc_raw - d_mean) / d_std, -10.0, 10.0)).to(self.device)
                            out = m(af, bf, src, dst, rev, mol_idx, nm, db).float().cpu().numpy() * y_std + y_mean
                            preds_list.append(out)
                            weights_list.append(w)

                w_arr = np.array(weights_list, dtype=np.float32)
                w_arr /= w_arr.sum()
                extra_outs, extra_ws = ([], [])
                if use_mega and (self.mega_ens.hybrid_models or self.mega_ens.hybrid6_models or self.mega_ens.gine_models):
                    fp_exact = feats[:, :FP_DIM].astype(np.float32).copy()
                    fp_exact[:, 6144:6311] = np.log1p(fp_exact[:, 6144:6311])
                    extra_outs, extra_ws = self.mega_ens.predict_batch(chunk, fp_exact, desc_raw)
                    preds_list.extend(extra_outs)
                stacked = np.stack(preds_list, axis=0)
                if extra_ws:
                    ew = np.asarray(extra_ws, dtype=np.float32)
                    ew = ew / ew.sum()
                    w_full = np.concatenate([0.08 * w_arr, 0.92 * ew])
                else:
                    w_full = w_arr
                mean_pred = np.tensordot(w_full, stacked, axes=([0], [0]))
                std_pred = np.std(stacked, axis=0) if len(preds_list) > 1 else np.zeros_like(mean_pred)

                for i, s in enumerate(chunk):
                    if len(self._mol_cache) >= 32768:
                        old = next(iter(self._mol_cache))
                        self._mol_cache.pop(old, None)
                        self._mol_std_cache.pop(old, None)
                    self._mol_cache[s] = mean_pred[i]
                    self._mol_std_cache[s] = std_pred[i]

        means = np.stack([self._mol_cache[s] for s in smiles_list], axis=0)
        stds = np.stack([self._mol_std_cache[s] for s in smiles_list], axis=0)
        return means, stds

    def predict_known_58(self, smiles_list: list[str]) -> np.ndarray:
        means, _ = self.predict_58_with_std(smiles_list, use_gnn=True, use_mega=True)
        return means

    def predict(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        uniq_smi = list(dict.fromkeys(s for s, _ in pairs))
        self.predict_known_58(uniq_smi)
        uniq_seq = list(dict.fromkeys(''.join(seq.upper().split()) for _, seq in pairs))
        for seq in uniq_seq:
            self._protein_params(seq)

        out = np.empty(len(pairs), dtype=np.float32)
        for i, (s, seq) in enumerate(pairs):
            m58 = self._mol_cache[s]
            p = self._prot_cache[''.join(seq.upper().split())]
            if p[0] == "known":
                out[i] = float(np.dot(m58, p[1]))
            else:
                _, alpha_z, cmu_hat, cstd_hat, alpha_svd = p
                rmu = float(np.mean(m58))
                r = m58 - rmu
                z = (r - self.col_mu) / self.col_std
                p_z = rmu + cmu_hat + cstd_hat * float(np.dot(z, alpha_z))
                p_s = rmu + float(np.dot(r, alpha_svd))
                out[i] = 0.5 * p_z + 0.5 * p_s
        return out.tolist()
