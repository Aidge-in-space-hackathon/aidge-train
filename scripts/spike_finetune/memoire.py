"""Tableau mémoire analytique de l'encodeur embarqué (g_a, + h_a/h_s pour l'hyperprior), exécution couche par couche."""
def layers(cin, N, M, hyper):
    # (nom, cin, cout, k, stride, gdn_apres)
    L = [("conv1", cin, N, 5, 2), ("gdn1", N, N, 0, 1), ("conv2", N, N, 5, 2), ("gdn2", N, N, 0, 1),
         ("conv3", N, N, 5, 2), ("gdn3", N, N, 0, 1), ("conv4", N, M, 5, 2)]
    if hyper:
        L += [("h_a1", M, N, 3, 1), ("h_a2", N, N, 5, 2), ("h_a3", N, N, 5, 2),
              ("h_s1", N, N, -5, 2), ("h_s2", N, N, -5, 2), ("h_s3", N, M, 3, 1)]
    return L

def params(L):
    p = conv = 0
    for n, ci, co, k, s in L:
        if k == 0: p += co * co + co              # GDN : gamma NxN + beta
        else: w = ci * co * k * k; conv += w; p += w + co
    return p, conv

def peak(L, H, W, cin):
    h, w, worst = H, W, 0
    # entrée de g_a ; pour h_s, la taille remonte
    for n, ci, co, k, s in L:
        ins = ci * h * w
        if k < 0: h2, w2 = h * s, w * s
        else: h2, w2 = -(-h // s), -(-w // s)
        outs = co * h2 * w2
        worst = max(worst, ins + outs)
        h, w = h2, w2
    return worst

MB = 1024 * 1024
print("| Variante | Poids FP32 | Poids INT8 (conv) + GDN FP32 | Pic act. FP32 tuile 64 | 128 | 256 | image 2352x1728 | conv1 seule, image entière |")
for hyper in (False, True):
    for cin in (1, 3):
        for N in (128, 96, 64):
            L = layers(cin, N, 192, hyper)
            p, conv = params(L)
            other = p - conv
            row = [f"{'hyper' if hyper else 'fact'} c{cin} N{N}", f"{p*4/1024:.0f} Kio", f"{(conv + other*4)/1024:.0f} Kio"]
            for T in (64, 128, 256):
                row.append(f"{peak(L, T, T, cin)*4/1024:.0f} Kio")
            row.append(f"{peak(L, 1728, 2352, cin)*4/MB:.0f} Mio")
            row.append(f"{N*864*1176*4/MB:.0f} Mio")
            print("| " + " | ".join(row) + " |")
