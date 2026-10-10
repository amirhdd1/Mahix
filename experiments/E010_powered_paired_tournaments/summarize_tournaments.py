import os
import json

base_dir = r"experiments\E010_powered_paired_tournaments"

configs = [
    ("Matchup 1: EGS-Full vs Conventional-Neural-Baseline", os.path.join(base_dir, "matchup1_egs_vs_baseline_results.json")),
    ("Matchup 2: EGS-Full vs Tactical-Adaptive (Verifier Marginal Value)", os.path.join(base_dir, "matchup2_egs_vs_tactical_adaptive_results.json")),
    ("Matchup 3: Tactical-Adaptive vs Fixed-T1", os.path.join(base_dir, "matchup3_tactical_adaptive_vs_fixed_t1_results.json")),
    ("Matchup 4: Tactical-Adaptive vs Fixed-T4", os.path.join(base_dir, "matchup4_tactical_adaptive_vs_fixed_t4_results.json")),
]

for title, path in configs:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
        
    stats = data["statistics"]
    timing = data["timing"]
    pairs = data["pair_results"]
    
    wins_a = 0
    draws = 0
    losses_a = 0
    
    white_wins = 0
    black_wins = 0
    draw_count = 0
    
    terminations = {}
    ply_counts = []
    
    for p in pairs:
        # Game 1: A is White, B is Black
        g1 = p["game1"]
        ply_counts.append(g1["ply_count"])
        t1 = g1["termination"]
        terminations[t1] = terminations.get(t1, 0) + 1
        if g1["result"] == "1-0":
            wins_a += 1
            white_wins += 1
        elif g1["result"] == "0-1":
            losses_a += 1
            black_wins += 1
        else:
            draws += 1
            draw_count += 1
            
        # Game 2: B is White, A is Black
        g2 = p["game2"]
        ply_counts.append(g2["ply_count"])
        t2 = g2["termination"]
        terminations[t2] = terminations.get(t2, 0) + 1
        if g2["result"] == "0-1":
            wins_a += 1
            black_wins += 1
        elif g2["result"] == "1-0":
            losses_a += 1
            white_wins += 1
        else:
            draws += 1
            draw_count += 1
            
    print("=" * 70)
    print(title)
    print("=" * 70)
    print(f"Total Games: {stats['total_games']} ({stats['pairs_count']} opening pairs)")
    print(f"Score: A={stats['total_score_a']:.1f} ({stats['score_rate_a']*100:.2f}%) | B={stats['total_games'] - stats['total_score_a']:.1f} ({(1-stats['score_rate_a'])*100:.2f}%)")
    print(f"Record (W-D-L for Engine A): {wins_a} - {draws} - {losses_a}")
    print(f"Color distribution: White wins={white_wins}, Black wins={black_wins}, Draws={draw_count}")
    print(f"Mean Game Plies: {sum(ply_counts)/len(ply_counts):.1f} (min {min(ply_counts)}, max {max(ply_counts)})")
    print(f"Cluster std dev (s_Y): {stats['cluster_s_Y']:.4f}")
    print(f"Cluster SE: {stats['se_score_rate']*100:.2f}%")
    print(f"Score Rate 95% CI: [{stats['ci_lower']*100:.2f}%, {stats['ci_upper']*100:.2f}%] (width: ±{stats['ci_half_width']*100:.2f}%)")
    print(f"Elo Difference: {stats['elo_point']:+.1f} Elo (95% CI: [{stats['elo_lower']:+.1f}, {stats['elo_upper']:+.1f}] Elo)")
    print(f"Bootstrap 95% Elo CI: [{stats['bootstrap_elo_ci'][0]:+.1f}, {stats['bootstrap_elo_ci'][1]:+.1f}] Elo")
    t_val = (stats['total_score_a'] / stats['pairs_count'] - 1.0) / (stats['cluster_s_Y'] / (stats['pairs_count'] ** 0.5))
    from scipy import stats as sp_stats
    p_val = 2.0 * (1.0 - sp_stats.t.cdf(abs(t_val), df=stats['pairs_count'] - 1))
    print(f"Paired t-test: t({stats['pairs_count'] - 1}) = {t_val:+.4f}, p = {p_val:.6e}")
    print(f"Timing: A mean {timing['engine_a_mean_movetime_ms']:.1f} ms (max {timing['engine_a_max_movetime_ms']:.1f} ms) | B mean {timing['engine_b_mean_movetime_ms']:.1f} ms (max {timing['engine_b_max_movetime_ms']:.1f} ms)")
    print("Terminations:", terminations)
    print()
