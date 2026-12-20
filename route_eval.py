import struct, sys
from collections import Counter, defaultdict

TOPK = 8
EXPERT_MB = 2.46

def read_requests(path):
    data = open(path, 'rb').read()
    off = 0
    reqs = []
    while off + 20 <= len(data):
        magic, rid, rounds, layers, pairs = struct.unpack_from('<Iiiii', data, off)
        assert magic == 0x514F5254, f'bad magic {magic:#x} at {off}'
        off += 20
        meta = []
        tops = []
        masks = []
        for _ in range(rounds):
            vals = struct.unpack_from('<15i', data, off)
            off += 60
            top = struct.unpack_from(f'<{layers*pairs}i', data, off)
            off += layers * pairs * 4
            mask = data[off:off + layers * pairs]
            off += layers * pairs
            meta.append(vals)
            tops.append(top)
            masks.append(mask)
        reqs.append((rid, meta, tops, masks, layers, pairs))
    return reqs

def evaluate(path):
    reqs = read_requests(path)
    budgets = [2, 4, 8]
    preds = ['prev', 'tok_last', 'tok_majority', 'popularity', 'union']
    # stats[pred][B] = [recall_num, recall_den, prec_num, prec_den, waste_experts]
    stats = {p: {b: [0, 0, 0, 0, 0.0] for b in budgets} for p in preds}
    layer_rounds = 0
    for rid, meta, tops, masks, layers, pairs in reqs:
        # per-layer history
        pop = [Counter() for _ in range(layers)]
        tok_votes = [defaultdict(Counter) for _ in range(layers)]
        tok_occ = [Counter() for _ in range(layers)]
        tok_last = [dict() for _ in range(layers)]
        prev_routed = [None] * layers
        prev_freq = [Counter() for _ in range(layers)]
        for ri, m in enumerate(meta):
            (_rid, pos, width, k_draft, accepted, next_tok, wide, anchor) = m[:8]
            draft = m[8:15]
            if wide or width < 1:
                continue
            rows_tok = [anchor] + [draft[i] for i in range(max(0, width - 1))]
            for L in range(layers):
                base = L * pairs
                routed = []
                miss = set()
                freq = Counter()
                for t in range(width):
                    for kk in range(TOPK):
                        p = t * TOPK + kk
                        e = tops[ri][base + p]
                        routed.append((t, e))
                        freq[e] += 1
                        if masks[ri][base + p] == 0:
                            miss.add(e)
                routed_set = set(freq)
                layer_rounds += 1

                def ranked_topB(ranked):
                    return {b: set(ranked[:b]) for b in budgets}

                cand = {}
                # (a) prev-round routes ranked by prev frequency
                if prev_routed[L] is not None:
                    ranked_a = [e for e, _ in prev_freq[L].most_common()]
                else:
                    ranked_a = []
                cand['prev'] = ranked_topB(ranked_a)
                # (b) token-keyed
                last_pool = Counter()
                for tok in rows_tok:
                    if tok in tok_last[L]:
                        for e in tok_last[L][tok]:
                            last_pool[e] += tok_votes[L][tok].get(e, 0)
                cand['tok_last'] = ranked_topB([e for e, _ in last_pool.most_common()])
                maj_pool = Counter()
                for tok in rows_tok:
                    occ = tok_occ[L][tok]
                    if occ == 0:
                        continue
                    for e, c in tok_votes[L][tok].items():
                        if c * 2 > occ:
                            maj_pool[e] += c
                cand['tok_majority'] = ranked_topB([e for e, _ in maj_pool.most_common()])
                # (c) popularity
                cand['popularity'] = ranked_topB([e for e, _ in pop[L].most_common()])
                # (d) union(prev, tok_last) ranked: prev membership, tok votes, popularity
                union_pool = set(ranked_a) | set(last_pool)
                union_ranked = sorted(
                    union_pool,
                    key=lambda e: (0 if e in prev_freq[L] else 1,
                                   -last_pool.get(e, 0),
                                   -pop[L].get(e, 0), e))
                cand['union'] = ranked_topB(union_ranked)

                for pname in preds:
                    for b in budgets:
                        pred = cand[pname][b]
                        s = stats[pname][b]
                        if miss:
                            s[0] += len(pred & miss)
                            s[1] += len(miss)
                        if pred:
                            s[2] += len(pred & routed_set)
                            s[3] += len(pred)
                            s[4] += len(pred - routed_set)

                # update histories with round r (available for rounds > r)
                for e, c in freq.items():
                    pop[L][e] += c
                prev_routed[L] = routed_set
                prev_freq[L] = freq
                for t in range(width):
                    tok = rows_tok[t]
                    exps = {e for (tt, e) in routed if tt == t}
                    tok_last[L][tok] = exps
                    tok_occ[L][tok] += 1
                    for e in exps:
                        tok_votes[L][tok][e] += 1
    print(f'layer-rounds evaluated: {layer_rounds}')
    print(f'{"predictor":<14}{"B":>3}{"recall%":>10}{"prec%":>9}{"waste_exp":>11}{"waste_MB/lr":>12}')
    gate = False
    for pname in preds:
        for b in budgets:
            rn, rd, pn, pd, waste = stats[pname][b]
            rec = 100.0 * rn / rd if rd else 0.0
            prec = 100.0 * pn / pd if pd else 0.0
            waste_per = waste / max(1, layer_rounds)
            print(f'{pname:<14}{b:>3}{rec:>10.1f}{prec:>9.1f}{waste_per:>11.3f}{waste_per*EXPERT_MB:>12.2f}')
            if b <= 4 and rec >= 70.0 and prec >= 80.0:
                gate = True
    print('GATE (recall>=70% & precision>=80% at B<=4):', 'PASS' if gate else 'FAIL')

if __name__ == '__main__':
    evaluate(sys.argv[1])
