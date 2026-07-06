#!/usr/bin/env python3
"""Generate the quantized network for the MPPT controller (stdlib only).

Fits a 2-4-4-1 ReLU MLP to a reference PV model (duty = 1 - Vmpp/Vout, boost
converter), quantizes to Q2.8, and emits weights/*.mem plus test/vectors.mem.
Golden duties use the same integer arithmetic as the RTL, so the testbench
check is bit-exact.
"""
import math
import random

random.seed(7)

# ---- reference PV model -----------------------------------------------------
VOUT = 42.0  # boost-converter output bus (V)

def vmpp(t_c, g):
    return 17.0 * (1.0 - 0.0037 * (t_c - 25.0)) + 1.5 * math.log10(g / 1000.0)

def duty_ref(t_c, g):
    return 1.0 - vmpp(t_c, g) / VOUT

# Normalization exactly as the RTL computes it: raw>>2 is the Q2.8 pattern.
def norm(t_raw, g_raw):
    return (t_raw >> 2) / 256.0, (g_raw >> 2) / 256.0

# ---- float MLP (2-4-4-1, ReLU) ----------------------------------------------
def make_net():
    he2, he4 = math.sqrt(2.0 / 2), math.sqrt(2.0 / 4)
    W1 = [[random.gauss(0, he2) for _ in range(2)] for _ in range(4)]
    b1 = [0.0] * 4
    W2 = [[random.gauss(0, he4) for _ in range(4)] for _ in range(4)]
    b2 = [0.0] * 4
    W3 = [random.gauss(0, he4) for _ in range(4)]
    b3 = 0.62
    return W1, b1, W2, b2, W3, b3

def forward(x, P):
    W1, b1, W2, b2, W3, b3 = P
    z1 = [b1[i] + sum(W1[i][j] * x[j] for j in range(2)) for i in range(4)]
    h1 = [max(0.0, z) for z in z1]
    z2 = [b2[i] + sum(W2[i][j] * h1[j] for j in range(4)) for i in range(4)]
    h2 = [max(0.0, z) for z in z2]
    y = b3 + sum(W3[k] * h2[k] for k in range(4))
    return z1, h1, z2, h2, y

def train(data, epochs=6000, lr=0.01, wd=1e-4):
    P = make_net()
    W1, b1, W2, b2, W3, b3 = P
    # Adam state, one slot per parameter group
    flat = lambda: [w for r in W1 for w in r] + b1 + \
                   [w for r in W2 for w in r] + b2 + W3 + [b3]
    m = [0.0] * len(flat())
    v = [0.0] * len(flat())
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = len(data)

    for ep in range(1, epochs + 1):
        gW1 = [[0.0] * 2 for _ in range(4)]; gb1 = [0.0] * 4
        gW2 = [[0.0] * 4 for _ in range(4)]; gb2 = [0.0] * 4
        gW3 = [0.0] * 4; gb3 = 0.0
        loss = 0.0
        for x, t in data:
            z1, h1, z2, h2, y = forward(x, (W1, b1, W2, b2, W3, b3))
            d = y - t
            loss += d * d
            dy = 2.0 * d / n
            for k in range(4):
                gW3[k] += dy * h2[k]
            gb3 += dy
            dz2 = [dy * W3[i] * (1.0 if z2[i] > 0 else 0.0) for i in range(4)]
            for i in range(4):
                gb2[i] += dz2[i]
                for j in range(4):
                    gW2[i][j] += dz2[i] * h1[j]
            dh1 = [sum(dz2[i] * W2[i][j] for i in range(4)) for j in range(4)]
            dz1 = [dh1[j] * (1.0 if z1[j] > 0 else 0.0) for j in range(4)]
            for i in range(4):
                gb1[i] += dz1[i]
                for j in range(2):
                    gW1[i][j] += dz1[i] * x[j]
        # weight decay on weights only
        for i in range(4):
            for j in range(2):
                gW1[i][j] += wd * W1[i][j]
            for j in range(4):
                gW2[i][j] += wd * W2[i][j]
            gW3[i] += wd * W3[i]

        grads = [g for r in gW1 for g in r] + gb1 + \
                [g for r in gW2 for g in r] + gb2 + gW3 + [gb3]
        params = flat()
        step = lr * (0.5 ** (ep // 4000))
        for k in range(len(params)):
            m[k] = beta1 * m[k] + (1 - beta1) * grads[k]
            v[k] = beta2 * v[k] + (1 - beta2) * grads[k] * grads[k]
            mh = m[k] / (1 - beta1 ** ep)
            vh = v[k] / (1 - beta2 ** ep)
            params[k] -= step * mh / (math.sqrt(vh) + eps)
        it = iter(params)
        for i in range(4):
            for j in range(2):
                W1[i][j] = next(it)
        for i in range(4):
            b1[i] = next(it)
        for i in range(4):
            for j in range(4):
                W2[i][j] = next(it)
        for i in range(4):
            b2[i] = next(it)
        for i in range(4):
            W3[i] = next(it)
        b3 = next(it)
        if ep % 3000 == 0:
            print(f"  epoch {ep:5d}  rmse {math.sqrt(loss / n):.6f}")
    return W1, b1, W2, b2, W3, b3

# ReLU nets are positively homogeneous: scale (W,b) of a layer by s>0 and its
# outgoing weights by 1/s without changing the function. Used to pull every
# parameter inside the Q2.8 range before quantization.
def rebalance(P, limit=1.9):
    W1, b1, W2, b2, W3, b3 = P
    m1 = max([abs(w) for r in W1 for w in r] + [abs(x) for x in b1])
    s1 = min(1.0, limit / m1)
    if s1 < 1.0:
        W1 = [[w * s1 for w in r] for r in W1]
        b1 = [x * s1 for x in b1]
        W2 = [[w / s1 for w in r] for r in W2]
    m2 = max([abs(w) for r in W2 for w in r] + [abs(x) for x in b2])
    s2 = min(1.0, limit / m2)
    if s2 < 1.0:
        W2 = [[w * s2 for w in r] for r in W2]
        b2 = [x * s2 for x in b2]
        W3 = [w / s2 for w in W3]
    m3 = max([abs(w) for w in W3] + [abs(b3)])
    assert m3 < limit, f"output layer params exceed Q2.8 range: {m3:.3f}"
    return W1, b1, W2, b2, W3, b3

# ---- Q2.8 integer model (mirrors the RTL bit-exactly) -------------------------
def q(x):
    v = int(round(x * 256))
    assert -512 <= v <= 511, f"quantized value out of range: {x}"
    return v

def sat10(v):
    return max(-512, min(511, v))

def dense_int(x, Wq, Bq):
    out = []
    for i in range(len(Bq)):
        acc = Bq[i] << 8
        for j, xj in enumerate(x):
            acc += Wq[i][j] * xj
        out.append(sat10(acc >> 8))  # arithmetic shift, matches >>> in RTL
    return out

def net_int(t_raw, g_raw, Q):
    W1q, b1q, W2q, b2q, W3q, b3q = Q
    h = [max(0, v) for v in dense_int([t_raw >> 2, g_raw >> 2], W1q, b1q)]
    h = [max(0, v) for v in dense_int(h, W2q, b2q)]
    y = dense_int(h, [W3q], [b3q])[0]
    return max(0, min(255, y))

# ---- emit --------------------------------------------------------------------
def write_mem(path, vals):
    with open(path, "w", newline="\n") as f:
        for v in vals:
            f.write(f"{v & 0x3FF:03x}\n")

def grid_err(Q):
    worst = 0.0
    for t_raw in range(0, 601, 10):
        for g_raw in range(100, 1001, 20):
            d = net_int(t_raw, g_raw, Q)
            worst = max(worst, abs(d - duty_ref(t_raw / 10.0, g_raw) * 256))
    return worst

def quantize(P):
    W1, b1, W2, b2, W3, b3 = P
    return ([[q(w) for w in r] for r in W1], [q(x) for x in b1],
            [[q(w) for w in r] for r in W2], [q(x) for x in b2],
            [q(w) for w in W3], q(b3))

def main():
    data = []
    for t_raw in range(0, 601, 40):
        for g_raw in range(100, 1001, 60):
            x = norm(t_raw, g_raw)
            data.append((x, duty_ref(t_raw / 10.0, g_raw)))
    print(f"training on {len(data)} samples")

    best_q, best_err = None, 1e9
    for seed in (7, 1, 3, 11, 42):
        random.seed(seed)
        try:
            Q = quantize(rebalance(train(data)))
        except AssertionError as e:
            print(f"seed {seed}: {e}")
            continue
        err = grid_err(Q)
        print(f"seed {seed}: max err {err:.2f} LSB")
        if err < best_err:
            best_q, best_err = Q, err
    Q = best_q
    W1q, b1q, W2q, b2q, W3q, b3q = Q

    write_mem("weights/weights1.mem", [w for r in W1q for w in r])
    write_mem("weights/biases1.mem", b1q)
    write_mem("weights/weights2.mem", [w for r in W2q for w in r])
    write_mem("weights/biases2.mem", b2q)
    write_mem("weights/weights3.mem", W3q)
    write_mem("weights/biases3.mem", [b3q])

    # accuracy of the quantized net vs the reference model, in duty LSB (1/256)
    worst = 0.0
    for t_raw in range(0, 601, 5):
        for g_raw in range(100, 1001, 10):
            d = net_int(t_raw, g_raw, Q)
            worst = max(worst, abs(d - duty_ref(t_raw / 10.0, g_raw) * 256))
    print(f"max |quantized - reference| over grid: {worst:.2f} LSB")

    # golden vectors: corners, grid points, randoms (incl. out-of-model inputs)
    random.seed(99)
    pts = [(0, 100), (0, 1000), (600, 100), (600, 1000), (300, 550),
           (250, 1000), (600, 500), (0, 500), (150, 250), (450, 750),
           (300, 40), (20, 60)]
    pts += [(random.randrange(0, 601), random.randrange(60, 1001))
            for _ in range(20)]
    with open("test/vectors.mem", "w", newline="\n") as f:
        for t_raw, g_raw in pts:
            d = net_int(t_raw, g_raw, Q)
            f.write(f"{(t_raw << 18) | (g_raw << 8) | d:07x}\n")
    print(f"wrote {len(pts)} golden vectors")

if __name__ == "__main__":
    main()
