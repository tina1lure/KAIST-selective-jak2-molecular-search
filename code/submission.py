"""AI Chemistry Final Project Loop v2: 2-Tier Fast MLP-GA + Full MLP+D-MPNN Rescoring + JAK2-First Pruning + Online Residual GP."""
from __future__ import annotations
import json, math, random, time
from pathlib import Path
import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import QED, rdFingerprintGenerator
from predictor import Predictor
from graph_ga import generate_offspring

RDLogger.DisableLog('rdApp.*')
_PATH6 = rdFingerprintGenerator.GetRDKitFPGenerator(minPath=1, maxPath=6, fpSize=2048)
_MORGAN_GP = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=1024)

def compute_F(j, l, q): return float(j - min(l, -8.1) + 10.0 * (1.0 - q))
def compute_F_lower(j, q): return float(j + 8.1 + 10.0 * (1.0 - q))

class ResidualTanimotoGP:
    def __init__(self, reg=0.18, scale=0.90):
        self.reg, self.scale, self.fps, self.alpha = reg, scale, [], None
    def fit(self, smi_to_res, mfp_cache):
        items = [(s, r) for s, r in smi_to_res.items() if math.isfinite(r) and mfp_cache.get(s) is not None]
        if len(items) < 2: self.alpha = None; return
        self.fps = [mfp_cache[s] for s, _ in items]
        y = np.array([r for _, r in items], dtype=np.float64)
        n = len(self.fps)
        K = np.array([DataStructs.BulkTanimotoSimilarity(self.fps[i], self.fps) for i in range(n)], dtype=np.float64)
        self.alpha = np.linalg.solve(K * K + self.reg * np.eye(n), y)
    def predict_delta(self, smiles_list, mfp_cache):
        if self.alpha is None or not self.fps: return np.zeros(len(smiles_list), dtype=np.float32)
        out = np.zeros(len(smiles_list), dtype=np.float32)
        for i, s in enumerate(smiles_list):
            fp = mfp_cache.get(s)
            if fp is not None:
                sims = np.array(DataStructs.BulkTanimotoSimilarity(fp, self.fps), dtype=np.float64)
                out[i] = float(np.dot(sims * sims, self.alpha)) * self.scale
        return out

def select_diverse_top_k(ranked_smiles, p6_cache, k, threshold=0.75):
    sel, sfps = [], []
    for s in ranked_smiles:
        fp = p6_cache.get(s)
        if fp is None: continue
        if sfps and max(DataStructs.BulkTanimotoSimilarity(fp, sfps)) >= threshold: continue
        sel.append(s); sfps.append(fp)
        if len(sel) >= k: break
    return sel

class Submission:
    def load(self, artifact_dir, device):
        self.artifact_dir = Path(artifact_dir)
        self.predictor = Predictor()
        self.predictor.load(self.artifact_dir, device)
        self.jak2_idx = self.predictor.targets.index('JAK2')
        self.lck_idx = self.predictor.targets.index('LCK')
        sd = json.loads((self.artifact_dir / 'loop_seeds.json').read_text(encoding='utf-8'))
        self.chembl_seeds = sd.get('chembl_seeds', [])
        self.dockstring_parents = sd.get('dockstring_parents', [])
        self.brics_frags = sd.get('brics_frags', [])

    def run(self, ctx):
        t_start = time.time()
        rng, top_k = random.Random(int(ctx.seed) + 222), int(ctx.top_k)
        p6_cache, mfp_cache, qed_cache = {}, {}, {}
        pred_jak2, pred_lck, pred_unc, has_full_gnn = {}, {}, {}, set()
        obs_jak2, obs_lck, obs_F = {}, {}, {}
        attempted_jak2, attempted_lck, ineligible, eligible_set = set(), set(), set(), set()
        gp_jak2, gp_lck = ResidualTanimotoGP(0.12, 1.00), ResidualTanimotoGP(0.12, 1.00)

        def register_and_score(smiles_list, use_gnn=False):
            to_score = [s for s in smiles_list if s not in (has_full_gnn if use_gnn else pred_jak2)]
            valid_new = []
            for s in to_score:
                if s not in qed_cache:
                    mol = Chem.MolFromSmiles(s)
                    if mol is None: ineligible.add(s); continue
                    qed_cache[s] = float(QED.qed(mol))
                    p6_cache[s] = _PATH6.GetFingerprint(mol)
                    mfp_cache[s] = _MORGAN_GP.GetFingerprint(mol)
                valid_new.append(s)
            if valid_new:
                if use_gnn:
                    for s in valid_new:
                        self.predictor._mol_cache.pop(s, None); self.predictor._mol_std_cache.pop(s, None)
                means, stds = self.predictor.predict_58_with_std(valid_new, use_gnn=use_gnn)
                for i, s in enumerate(valid_new):
                    pred_jak2[s] = float(means[i, self.jak2_idx])
                    pred_lck[s] = float(means[i, self.lck_idx])
                    pred_unc[s] = float(0.5 * (stds[i, self.jak2_idx] + stds[i, self.lck_idx]))
                    if use_gnn: has_full_gnn.add(s)

        def check_eligible_batch(smiles_list):
            unchecked = [s for s in smiles_list if s not in eligible_set and s not in ineligible]
            if unchecked:
                for raw_s, row in zip(unchecked, ctx.check_candidates(unchecked)):
                    csmi = row.get('canonical_smiles') or raw_s
                    if row.get('reason') in ('invalid_molecule', 'training_molecule'):
                        ineligible.add(raw_s); ineligible.add(csmi)
                    else:
                        eligible_set.add(csmi)
                        if csmi != raw_s: ineligible.add(raw_s)
            return [s for s in smiles_list if s in eligible_set]

        def posterior_F(smiles_list, unc_weight=0.25):
            dj = gp_jak2.predict_delta(smiles_list, mfp_cache)
            dl = gp_lck.predict_delta(smiles_list, mfp_cache)
            out = {}
            for i, s in enumerate(smiles_list):
                if s in obs_F: out[s] = obs_F[s]; continue
                pj = obs_jak2[s] if s in obs_jak2 else (pred_jak2[s] + float(dj[i]))
                pl = obs_lck[s] if s in obs_lck else (pred_lck[s] + float(dl[i]))
                u = 0.0 if (s in obs_jak2 and s in obs_lck) else pred_unc.get(s, 0.0)
                out[s] = compute_F(pj, pl, qed_cache[s]) + unc_weight * u
            return out

        def get_best_diverse_20():
            confirmed = sorted(obs_F.keys(), key=lambda s: obs_F[s])
            unconfirmed = [s for s in eligible_set if s not in obs_F and s in pred_jak2]
            post_u = posterior_F(unconfirmed, unc_weight=0.40) if unconfirmed else {}
            combined = [(obs_F[s], s) for s in confirmed] + [(post_u[s] + 0.40, s) for s in unconfirmed]
            combined.sort(key=lambda x: x[0])
            ranked = [s for _, s in combined]
            chosen = select_diverse_top_k(ranked, p6_cache, k=top_k, threshold=0.75)
            valid = [r['canonical_smiles'] for r in ctx.check_candidates(chosen) if r['eligible']]
            if len(valid) < top_k:
                vs = set(valid)
                extra = [s for s in ranked if s not in vs][:200]
                valid = [r['canonical_smiles'] for r in ctx.check_candidates(valid + extra) if r['eligible']][:top_k]
            return valid

        def submit_current():
            valid = get_best_diverse_20()
            if valid: ctx.submit_candidates(valid)
            return valid

        def run_ga_burst(seed_parents, generations, pop_size, offspring_per_gen, unc_weight=0.25, time_cap=150.0):
            t0 = time.time()
            parents = list(dict.fromkeys(seed_parents))
            seen = set(pred_jak2.keys()) | ineligible
            for _ in range(generations):
                if ctx.remaining_time() < 120 or (time.time() - t0) > time_cap: break
                children = generate_offspring(parents, offspring_per_gen, rng, self.brics_frags, seen, min_qed=0.74)
                if not children: break
                c_smis = [s for s, _ in children]; seen.update(c_smis)
                valid_smis = check_eligible_batch(c_smis)
                if not valid_smis: continue
                register_and_score(valid_smis, use_gnn=False)
                cand_pool = [s for s in (set(parents) | set(valid_smis)) if s in pred_jak2]
                scores = posterior_F(cand_pool, unc_weight=unc_weight)
                ranked = sorted(cand_pool, key=lambda s: scores[s])
                div_e = select_diverse_top_k(ranked, p6_cache, k=min(60, pop_size // 2), threshold=0.64)
                raw_e = [s for s in ranked if s not in set(div_e)][:max(15, pop_size - len(div_e))]
                parents = div_e + raw_e
            undocked_all = [s for s in eligible_set if s not in attempted_jak2 and s in pred_jak2]
            if undocked_all:
                sf = posterior_F(undocked_all, unc_weight=0.15)
                register_and_score(sorted(undocked_all, key=lambda s: sf[s])[:500], use_gnn=True)

        valid_seeds = check_eligible_batch(self.chembl_seeds[:1500])
        register_and_score(valid_seeds, use_gnn=False)
        register_and_score(self.dockstring_parents[:320], use_gnn=False)
        submit_current()

        init_s = posterior_F(valid_seeds, unc_weight=0.25)
        initial_parents = sorted(valid_seeds, key=lambda s: init_s[s])[:100] + self.dockstring_parents[:120]
        run_ga_burst(initial_parents, generations=65, pop_size=140, offspring_per_gen=1200, unc_weight=0.12, time_cap=525.0)
        submit_current()

        dock_step, pruned_lck_count, ga_rounds_done = 0, 0, 0
        while ctx.remaining_docking_budget() >= 1 and ctx.remaining_time() > 60:
            if dock_step > 0 and dock_step % 7 == 0 and ctx.remaining_time() > 160 and ga_rounds_done < 11:
                ga_rounds_done += 1
                gp_jak2.fit({s: obs_jak2[s] - pred_jak2[s] for s in obs_jak2 if s in pred_jak2}, mfp_cache)
                gp_lck.fit({s: obs_lck[s] - pred_lck[s] for s in obs_lck if s in pred_lck}, mfp_cache)
                best_obs = sorted(obs_F.keys(), key=lambda s: obs_F[s])[:30]
                best_jak = sorted(obs_jak2.keys(), key=lambda s: compute_F_lower(obs_jak2[s], qed_cache[s]))[:25]
                el_list = [s for s in eligible_set if s in pred_jak2]
                el_s = posterior_F(el_list, unc_weight=0.20)
                h2l_p = list(dict.fromkeys(best_obs + best_jak + sorted(el_list, key=lambda s: el_s[s])[:50]))
                run_ga_burst(h2l_p, generations=23, pop_size=120, offspring_per_gen=900, unc_weight=0.10, time_cap=143.8)

            if len(obs_jak2) >= 3:
                gp_jak2.fit({s: obs_jak2[s] - pred_jak2[s] for s in obs_jak2 if s in pred_jak2}, mfp_cache)
            if len(obs_lck) >= 3:
                gp_lck.fit({s: obs_lck[s] - pred_lck[s] for s in obs_lck if s in pred_lck}, mfp_cache)

            conf_sorted = sorted(obs_F.keys(), key=lambda s: obs_F[s])
            conf_div20 = select_diverse_top_k(conf_sorted, p6_cache, k=top_k, threshold=0.75)
            conf_fps = [p6_cache[s] for s in conf_div20]
            global_cutoff = obs_F[conf_div20[-1]] if len(conf_div20) >= top_k else (min(-1.58, obs_F[conf_div20[-1]] + 0.15) if conf_div20 else -1.35)

            undocked = [s for s in eligible_set if s not in attempted_jak2 and s in pred_jak2]
            if not undocked: break
            unc_w = 0.10 if ctx.remaining_docking_budget() > 25 else 0.25
            post = posterior_F(undocked, unc_weight=unc_w)
            shortlist_raw = sorted(undocked, key=lambda s: post[s])[:800]
            def _gain(s):
                clashes = [obs_F[conf_div20[i]] for i, sim in enumerate(DataStructs.BulkTanimotoSimilarity(p6_cache[s], conf_fps)) if sim >= 0.75] if conf_fps else []
                ref = min(clashes) if clashes else (global_cutoff if len(conf_div20) >= top_k else 0.5)
                return ref - post[s]
            shortlist = sorted(shortlist_raw, key=_gain, reverse=True)[:400]
            need_gnn = [s for s in shortlist[:128] if s not in has_full_gnn]
            if need_gnn:
                register_and_score(need_gnn, use_gnn=True)
                post = posterior_F(shortlist, unc_weight=unc_w)

            best_cand, best_gain = None, -1e9
            for s in shortlist:
                clashes = [obs_F[conf_div20[i]] for i, sim in enumerate(DataStructs.BulkTanimotoSimilarity(p6_cache[s], conf_fps)) if sim >= 0.75] if conf_fps else []
                ref = min(clashes) if clashes else (global_cutoff if len(conf_div20) >= top_k else 0.5)
                gain = ref - post[s]
                if gain > best_gain: best_gain, best_cand = gain, s
            if best_cand is None: break

            attempted_jak2.add(best_cand); dock_step += 1
            try:
                j_score = float(ctx.dock_jak2(best_cand))
                if not math.isfinite(j_score): continue
                obs_jak2[best_cand] = j_score
            except RuntimeError:
                continue

            f_low = compute_F_lower(j_score, qed_cache[best_cand])
            clashes = [obs_F[conf_div20[i]] for i, sim in enumerate(DataStructs.BulkTanimotoSimilarity(p6_cache[best_cand], conf_fps)) if sim >= 0.75] if conf_fps else []
            local_cutoff = min(clashes) if clashes else global_cutoff
            if f_low >= local_cutoff or ctx.remaining_docking_budget() < 1:
                pruned_lck_count += 1; continue

            attempted_lck.add(best_cand)
            try:
                l_score = float(ctx.dock_lck(best_cand))
                if math.isfinite(l_score):
                    obs_lck[best_cand] = l_score
                    obs_F[best_cand] = compute_F(j_score, l_score, qed_cache[best_cand])
            except RuntimeError:
                continue
            submit_current()

        final_valid = submit_current()
        print(json.dumps({'gemini_loop_summary': {
            'elapsed_s': round(time.time() - t_start, 2), 'docked_jak2': len(obs_jak2),
            'docked_lck': len(obs_lck), 'pruned_lck': pruned_lck_count, 'confirmed_complete': len(obs_F),
            'ga_rounds': ga_rounds_done, 'pool_size': len(eligible_set),
            'top20_confirmed_mean_F': float(np.mean([obs_F[s] for s in final_valid if s in obs_F])) if any(s in obs_F for s in final_valid) else None,
            'top20_confirmed_count': sum(1 for s in final_valid if s in obs_F),
        }}), flush=True)
        ctx.finish()
