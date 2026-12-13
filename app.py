import numpy as np
import pandas as pd
import streamlit as st
from scipy.linalg import null_space, orth, lu

st.set_page_config(page_title="Solver SPL Pipa Air", page_icon=":material/water_drop:", layout="wide")
st.html("""<style>
.block-container { max-width: 1180px; padding-top: 56px; }
h1 { font-size: 26px !important; font-weight: 600 !important; padding-bottom: 0 !important; }
h3 { font-size: 17px !important; font-weight: 600 !important; }
</style>""")
st.title("Debit jaringan pipa air")
st.caption("Solver Ax = b · Portofolio Aljabar Matriks, Topik 2 · Semester Gasal 2026/2027")

NODES = ["A", "B", "C", "D"]
POS = {"A": (0.0, 1.0), "D": (2.0, 1.0), "B": (0.0, 0.0), "C": (2.0, 0.0)}
DEFAULT_EDGES = [("A", "B"), ("A", "C"), ("D", "B"), ("D", "C")]  # x1..x4 sesuai soal
DEFAULT_B = {"A": 60.0, "B": -35.0, "C": -55.0, "D": 30.0}
COLS = ["x1", "x2", "x3", "x4"]

TASKS = [
    ("1", "Periksa apakah kolom A bergantung linier. Tentukan relasinya, rank, basis ruang kolom, dan dimensi.",
     "Relasi kolom, rank, basis"),
    ("2", "Tulis syarat konsistensi dari rank [A | b]. Tentukan basis ruang null dan tafsirkan secara fisik. Tuliskan solusi umum dan rentang nilai parameter yang masuk akal.",
     "Solusi umum dan makna ruang null"),
    ("3", "Tunjukkan vektor yang tegak lurus terhadap setiap baris A. Cari solusi dengan norma terkecil.",
     "Solusi norma minimum"),
    ("4", "Ubah satu data menjadi tidak konsisten. Cari solusi kuadrat terkecil dan periksa residual.",
     "Solusi kuadrat terkecil dan residual"),
    ("5", "Cari nilai eigen dan vektor eigen A. Lakukan diagonalisasi.",
     "Nilai eigen, vektor eigen, diagonalisasi"),
    ("6", "Lakukan salah satu atau beberapa pemetaan x menjadi Ax sebagai transformasi linier. Tentukan kernel, range, dan periksa rank + nullity.",
     "Kernel, range, rank-nullity"),
    ("7", "Lakukan LU, tunjukkan pivot nol, hitung nilai singular dan bahas sparsitas matriks kelompok Anda.",
     "LU, SVD, pseudoinvers, ukuran penyimpanan sparse"),
]


# ---------- helpers ----------
def edges_to_matrix(edges):
    """b_i = air masuk bersih di simpul i. Pipa u->v: keluar dari u, masuk ke v."""
    A = np.zeros((len(NODES), len(edges)))
    for j, (u, v) in enumerate(edges):
        A[NODES.index(u), j] = -1.0
        A[NODES.index(v), j] = +1.0
    return A


def analyze(A, b):
    rA = int(np.linalg.matrix_rank(A))
    rAb = int(np.linalg.matrix_rank(np.column_stack([A, b])))
    x_p = np.linalg.pinv(A) @ b
    N = null_space(A)
    if rA < rAb:
        status = "none"
    elif N.shape[1] == 0:
        status = "unique"
    else:
        status = "infinite"
    return {"status": status, "rA": rA, "rAb": rAb, "x_p": x_p, "N": N}


def pivot_cols(A):
    cols = []
    for j in range(A.shape[1]):
        if np.linalg.matrix_rank(A[:, cols + [j]]) > len(cols):
            cols.append(j)
    return cols


def relation_str(v):
    v = v / v[np.argmax(np.abs(v))]
    s = ""
    first = True
    for j, c in enumerate(v):
        if abs(c) < 1e-9:
            continue
        mag = "" if abs(abs(c) - 1) < 1e-9 else f"{abs(c):.3g}·"
        term = f"{mag}c{j+1}"
        if first:
            s += ("−" if c < 0 else "") + term
            first = False
        else:
            s += (" − " if c < 0 else " + ") + term
    return s + " = 0"


def feasible_range(x_p, N):
    """Range t agar semua debit >= 0, untuk ruang null berdimensi 1."""
    if N.shape[1] != 1:
        return None
    lo, hi = -np.inf, np.inf
    for xp, nv in zip(x_p, N[:, 0]):
        if abs(nv) < 1e-9:
            if xp < -1e-9:
                return "kosong"
        elif nv > 0:
            lo = max(lo, -xp / nv)
        else:
            hi = min(hi, -xp / nv)
    return lo, hi


def draw_network(edges, x, b):
    """SVG: pipa berbentuk tabung dengan ujung terbuka, panah digeser dari garis pusat,
    tebal panah sebanding |debit|, panah oranye jika debit negatif."""
    dark = st.context.theme.type == "dark"
    ink, card, blue, orange = (("#dce3e6", "#20272c", "#5fb3c9", "#e0a060") if dark
                               else ("#263238", "#ffffff", "#1f6f8b", "#b8651b"))
    wall = "#4b5a63" if dark else "#9aa6ad"
    xy = {"A": (100, 80), "D": (500, 80), "B": (100, 320), "C": (500, 320)}
    stubs = {"A": (30, 80), "B": (30, 320), "C": (570, 320), "D": (570, 80)}
    peak = max(float(np.max(np.abs(x))), 1e-9)

    def tube(p1, p2):
        return (f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" '
                f'stroke="{wall}" stroke-width="16" stroke-linecap="round"/>'
                f'<line x1="{p1[0]:.1f}" y1="{p1[1]:.1f}" x2="{p2[0]:.1f}" y2="{p2[1]:.1f}" '
                f'stroke="{card}" stroke-width="9" stroke-linecap="round"/>')

    body, lines, labels = [], [], []

    # pipa utama dari skema soal
    for j, (u, v) in enumerate(DEFAULT_EDGES):
        p1, p2 = np.array(xy[u], float), np.array(xy[v], float)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        body.append(tube(p1 + d * 24, p2 - d * 24))

    # cabang pipa dekoratif yang berakhir terbuka (bukan bagian perhitungan)
    for name, end in stubs.items():
        p1, p2 = np.array(xy[name], float), np.array(end, float)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        body.append(tube(p1 + d * 24, p2))
        body.append(f'<ellipse cx="{p2[0]:.1f}" cy="{p2[1]:.1f}" rx="5" ry="10" '
                    f'fill="{card}" stroke="{wall}" stroke-width="3"/>')

    # panah aliran dan label
    for j, (u, v) in enumerate(edges):
        s0, s1 = (np.array(xy[n], float) for n in DEFAULT_EDGES[j])
        lx, ly = s0 + (s1 - s0) * (0.5 if s0[0] == s1[0] else 0.3)
        col = blue
        if x[j] < -1e-9:
            u, v, col = v, u, orange
        p1, p2 = np.array(xy[u], float), np.array(xy[v], float)
        d = (p2 - p1) / np.linalg.norm(p2 - p1)
        side = np.array([-d[1], d[0]])
        off = side * 10  # geser ke samping dari garis pusat pipa
        start = p1 + d * 40 + off
        tip = p2 - d * 40 + off
        base = tip - d * 18
        head = " ".join(f"{a:.1f},{c:.1f}" for a, c in (tip, base + side * 9, base - side * 9))
        lines.append(f'<line x1="{start[0]:.1f}" y1="{start[1]:.1f}" x2="{base[0]:.1f}" y2="{base[1]:.1f}" '
                     f'stroke="{col}" stroke-width="{2 + 4 * abs(x[j]) / peak:.1f}" stroke-linecap="round"/>'
                     f'<polygon points="{head}" fill="{col}"/>')
        labels.append(f'<rect x="{lx-46:.0f}" y="{ly-14:.0f}" width="92" height="28" rx="14" fill="{card}" stroke="{col}"/>'
                      f'<text x="{lx:.0f}" y="{ly+5:.0f}" text-anchor="middle" font-size="14" fill="{ink}">'
                      f'x{j+1} · {abs(x[j]):.1f}</text>')

    # simpul dan nilai b
    for name, (px, py) in xy.items():
        ty = py - 40 if py < 200 else py + 52
        labels.append(f'<circle cx="{px}" cy="{py}" r="24" fill="{ink}"/>'
                      f'<text x="{px}" y="{py+6}" text-anchor="middle" font-size="17" font-weight="600" fill="{card}">{name}</text>'
                      f'<text x="{px}" y="{ty}" text-anchor="middle" font-size="14" fill="{ink}">b = {b[NODES.index(name)]:+.1f}</text>')

    st.markdown('<svg viewBox="0 0 600 390" width="100%" role="img" aria-label="Skema jaringan pipa">'
                + "".join(body + lines + labels) + "</svg>", unsafe_allow_html=True)


# ---------- state & randomizer ----------
def init_state():
    for n in NODES:
        st.session_state.setdefault(f"b_{n}", DEFAULT_B[n])
    for j in range(4):
        st.session_state.setdefault(f"rev_{j}", False)
    st.session_state.setdefault("mat_ver", 0)
    if "mat_df" not in st.session_state:
        A0 = edges_to_matrix(DEFAULT_EDGES)
        b0 = np.array([DEFAULT_B[n] for n in NODES])
        st.session_state["mat_df"] = pd.DataFrame(np.column_stack([A0, b0]), columns=COLS + ["b"])


def set_pipe_random(kind):
    rng = np.random.default_rng()
    if kind == "inf":
        bA, bB, bC = map(float, rng.integers(-60, 61, 3))
        bD = -(bA + bB + bC)
    else:
        bA, bB, bC, bD = map(float, rng.integers(-60, 61, 4))
        if bA + bB + bC + bD == 0:
            bD += 5.0
    for n, v in zip(NODES, [bA, bB, bC, bD]):
        st.session_state[f"b_{n}"] = v


def set_matrix_random(kind):
    rng = np.random.default_rng()
    A = b = None
    for _ in range(300):
        if kind == "unique":
            Ct = rng.integers(-5, 6, (4, 4)).astype(float)
            if np.linalg.matrix_rank(Ct) == 4:
                A, b = Ct, rng.integers(-10, 11, 4).astype(float)
                break
        else:
            r = 2 if kind == "inf2" else 3
            Ct = (rng.integers(-3, 4, (4, r)) @ rng.integers(-3, 4, (r, 4))).astype(float)
            if np.linalg.matrix_rank(Ct) != r:
                continue
            if kind == "none":
                bt = rng.integers(-10, 11, 4).astype(float)
                if np.linalg.matrix_rank(np.column_stack([Ct, bt])) > r:
                    A, b = Ct, bt
                    break
            else:
                A, b = Ct, Ct @ rng.integers(-3, 4, 4).astype(float)
                break
    if A is None:
        return
    st.session_state["mat_df"] = pd.DataFrame(np.column_stack([A, b]), columns=COLS + ["b"])
    st.session_state["mat_ver"] += 1


init_state()

# ---------- task table ----------
with st.expander("Uraian tugas portofolio (Tabel 1)"):
    st.markdown("| No | Tugas | Keluaran portofolio |\n|---|---|---|\n" +
                "\n".join(f"| {no} | {t} | {o} |" for no, t, o in TASKS))

# ---------- mode & randomizer ----------
mode = st.segmented_control("Mode input", ["Jaringan pipa", "Matriks bebas"],
                            default="Jaringan pipa", required=True)
pipe_mode = mode == "Jaringan pipa"

with st.container(horizontal=True, vertical_alignment="center"):
    st.markdown("Acak data:", width="content")
    if pipe_mode:
        st.button("Ada loop (∞ solusi)", on_click=set_pipe_random, args=("inf",))
        st.button("Tanpa solusi", on_click=set_pipe_random, args=("none",))
    else:
        for label, kind in [("Solusi unik", "unique"), ("Null dim 1", "inf1"),
                            ("Null dim 2", "inf2"), ("Tanpa solusi", "none")]:
            st.button(label, on_click=set_matrix_random, args=(kind,))

# ---------- input ----------
if pipe_mode:
    edges = [(v, u) if st.session_state[f"rev_{j}"] else (u, v)
             for j, (u, v) in enumerate(DEFAULT_EDGES)]
    A = edges_to_matrix(edges)
    b = np.array([st.session_state[f"b_{n}"] for n in NODES], dtype=float)
    row_names = [f"Simpul {m}" for m in NODES]
else:
    edges = None
    st.subheader("Matriks A dan vektor b")
    st.caption("Edit langsung di tabel. Kolom terakhir adalah b. Ukuran tetap 4×4.")
    edited = st.data_editor(st.session_state["mat_df"], num_rows="fixed", hide_index=True,
                            key=f"ed_{st.session_state['mat_ver']}")
    A = edited[COLS].to_numpy(float)
    b = edited["b"].to_numpy(float)
    row_names = [f"Persamaan {i+1}" for i in range(A.shape[0])]

n = A.shape[1]
res = analyze(A, b)

# ---------- status ----------
ranks = f"rank(A) = {res['rA']} · rank[A|b] = {res['rAb']} · {n} variabel"
if res["status"] == "unique":
    st.success(f"**Solusi unik** · {ranks}", icon=":material/check_circle:")
elif res["status"] == "infinite":
    st.info(f"**Tak hingga solusi** · {ranks} · atur parameter ruang null (dimensi {res['N'].shape[1]})",
            icon=":material/all_inclusive:")
else:
    st.error(f"**Tidak ada solusi** · {ranks} · yang tampil solusi kuadrat terkecil",
             icon=":material/error:")


def null_sliders():
    x = res["x_p"].copy()
    if res["status"] == "infinite":
        tvals = np.array([st.slider(f"Parameter t{i+1} (arah v{i+1})", -100.0, 100.0, 0.0, 0.5, key=f"t{i}")
                          for i in range(res["N"].shape[1])])
        x = x + res["N"] @ tvals
    return x


# ---------- pipe diagram + input ----------
if pipe_mode:
    left, right = st.columns([3, 2], gap="large")
    with left:
        with st.container(border=True):
            diagram = st.empty()
            st.caption("Debit dalam L/s. Tebal pipa sebanding debit, oranye berarti berbalik arah")
        x_show = null_sliders()
        with diagram:
            draw_network(edges, x_show, b)
    with right:
        st.subheader("Air di simpul (L/s)")
        st.caption("b = air masuk bersih dari pipa. Positif berarti simpul menerima air")
        cols = st.columns(2)
        for i, name in enumerate(NODES):
            cols[i % 2].number_input(f"Simpul {name}", step=5.0, key=f"b_{name}")
        st.subheader("Ruas pipa")
        for j, (u, v) in enumerate(edges):
            with st.container(border=True):
                c1, c2, c3 = st.columns([2, 2, 2], vertical_alignment="center")
                c1.markdown(f"**x{j+1}** {u} → {v}")
                c2.markdown(f"`{abs(x_show[j]):.2f}` " + ("berbalik" if x_show[j] < -1e-9 else "searah"))
                c3.toggle("Balik ruas", key=f"rev_{j}")
else:
    x_show = null_sliders()

# ---------- 7 concepts ----------
st.divider()
st.subheader("Tujuh konsep aljabar matriks")
t1, t2, t3, t4, t5, t6, t7 = st.tabs([
    "Dependensi", "Ruang null", "Norma minimum", "Kuadrat terkecil",
    "Eigen", "Transformasi", "LU & SVD"])

N = res["N"]
rk = res["rA"]

with t1:
    st.caption(f"Tugas 1: {TASKS[0][1]}")
    st.dataframe(pd.DataFrame(np.round(A, 3), columns=COLS, index=row_names))
    st.markdown(f"- **Rank(A)** = {rk}, **dimensi ruang kolom** = {rk}, "
                f"**dimensi ruang null** = {n - rk}")
    if N.shape[1] > 0:
        st.markdown("- **Kolom bergantung linier.** Relasi dari basis ruang null:")
        for i in range(N.shape[1]):
            st.markdown(f"  - ${relation_str(N[:, i])}$")
    else:
        st.markdown("- **Kolom bebas linier.** Tidak ada relasi antar kolom.")
    piv = pivot_cols(A)
    st.markdown("- **Basis ruang kolom** (kolom asli yang bebas linier): " +
                ", ".join(f"c{j+1}" for j in piv))

with t2:
    st.caption(f"Tugas 2: {TASKS[1][1]}")
    st.markdown(f"- **Syarat konsistensi**: rank[A | b] = rank(A). Di sini "
                f"{rk} vs {res['rAb']} → "
                f"{'terpenuhi (konsisten)' if res['status'] != 'none' else 'tidak terpenuhi'}.")
    if N.shape[1] > 0:
        st.markdown(f"- **Basis ruang null** (dimensi {N.shape[1]}):")
        st.dataframe(pd.DataFrame(np.round(N, 4), index=COLS,
                                  columns=[f"v{i+1}" for i in range(N.shape[1])]))
        terms = " + ".join(f"t{i+1} v{i+1}" for i in range(N.shape[1]))
        st.markdown(f"- **Solusi umum**: x = x_p + {terms}, dengan x_p = "
                    f"`{np.round(res['x_p'], 4).tolist()}`.")
    if pipe_mode and N.shape[1] == 1:
        fr = feasible_range(res["x_p"], N)
        if fr == "kosong":
            st.markdown("- **Rentang t**: tidak ada, karena salah satu debit tetap negatif.")
        elif fr is not None:
            lo, hi = fr
            st.markdown(f"- **Rentang t masuk akal** (semua debit ≥ 0): "
                        f"{lo:.2f} ≤ t ≤ {hi:.2f}")
    if pipe_mode:
        st.markdown("- **Tafsir fisik**: vektor null menunjukkan debit yang berputar melingkar "
                    "di dalam loop. Debit ini tidak mengubah neraca air di setiap simpul, "
                    "jadi banyak kombinasi aliran tetap memenuhi kondisi.")
    if res["status"] == "none":
        st.markdown("- Karena tidak konsisten, tidak ada solusi umum. Lihat tab 4.")

with t3:
    x_min = np.linalg.pinv(A) @ b
    st.caption(f"Tugas 3: {TASKS[2][1]}")
    st.markdown(f"- **Solusi norma minimum** x_min = A⁺b = `{np.round(x_min, 4).tolist()}`")
    st.markdown(f"- **Norma** ‖x_min‖₂ = {np.linalg.norm(x_min):.4f}")
    if N.shape[1] > 0:
        st.markdown(f"- **Vektor tegak lurus baris A**: ‖A·N‖ = {np.linalg.norm(A @ N):.2e} "
                    "(≈ 0 berarti setiap vektor null tegak lurus terhadap semua baris A).")
        orth_err = np.linalg.norm(N.T @ x_min)
        st.markdown(f"- **Ortogonalitas**: ‖Nᵀ x_min‖ = {orth_err:.2e} (harus ≈ 0, "
                    "artinya x_min tegak lurus ruang null).")
    with st.expander("Matriks pseudoinvers A⁺"):
        st.dataframe(pd.DataFrame(np.round(np.linalg.pinv(A), 4)))

with t4:
    st.caption(f"Tugas 4: {TASKS[3][1]}")
    b_inc = b.copy()
    b_inc[-1] += 4.0
    res_inc = analyze(A, b_inc)
    x_ls = np.linalg.pinv(A) @ b_inc
    r_vec = b_inc - A @ x_ls
    st.markdown(f"- Persamaan terakhir dinaikkan **+4**. Status baru: "
                f"rank(A) = {res_inc['rA']}, rank[A|b'] = {res_inc['rAb']} → "
                f"{'konsisten' if res_inc['status'] != 'none' else 'tidak konsisten'}.")
    c1, c2, c3 = st.columns(3)
    c1.write("**b′**")
    c1.write(np.round(b_inc, 4))
    c2.write("**x̂ (kuadrat terkecil)**")
    c2.write(np.round(x_ls, 4))
    c3.write(f"**Residual r** (‖r‖₂ = {np.linalg.norm(r_vec):.4f})")
    c3.write(np.round(r_vec, 4))
    st.markdown(f"- **Cek ortogonalitas** Aᵀr = `{np.round(A.T @ r_vec, 8).tolist()}` (harus ≈ 0).")

with t5:
    st.caption(f"Tugas 5: {TASKS[4][1]}")
    if A.shape[0] != A.shape[1]:
        st.warning("Eigen hanya didefinisikan untuk matriks persegi.")
    else:
        vals, P = np.linalg.eig(A)
        st.markdown("**Nilai eigen λ:**")
        st.code(np.array2string(np.round(vals, 4)))
        st.markdown("**Vektor eigen (kolom matriks P):**")
        st.code(np.array2string(np.round(P, 4)))
        st.markdown("**Polinomial karakteristik det(λI − A)** (koefisien dari λⁿ ke λ⁰):")
        st.code(np.array2string(np.round(np.poly(A), 4)))
        n_zero = int(np.sum(np.abs(vals) < 1e-8))
        if n_zero:
            st.markdown(f"- Nilai eigen 0 muncul {n_zero} kali, jadi det(A) = 0 dan A singular.")
        if np.linalg.matrix_rank(P) == n:
            D = np.linalg.inv(P) @ A @ P
            st.markdown("**Diagonalisasi D = P⁻¹AP:**")
            st.code(np.array2string(np.round(D, 4)))
            st.markdown("- Karena n vektor eigen bebas linier, A = P D P⁻¹.")
        else:
            st.warning("A tidak punya n vektor eigen yang bebas linier, "
                       "sehingga tidak dapat didiagonalisasi.")

with t6:
    st.caption(f"Tugas 6: {TASKS[5][1]}")
    st.markdown(f"- **Rank** (dimensi range) = {rk}, **nullity** (dimensi kernel) = {n - rk}, "
                f"**rank + nullity** = {rk + (n - rk)} = n.")
    if N.shape[1] > 0:
        st.markdown("- **Kernel** (basis):")
        st.dataframe(pd.DataFrame(np.round(N, 4), index=COLS,
                                  columns=[f"k{i+1}" for i in range(N.shape[1])]))
    else:
        st.markdown("- **Kernel** = {0}, hanya vektor nol.")
    Bsp = orth(A)
    if Bsp.shape[1] > 0:
        st.markdown("- **Range** (basis ortonormal):")
        st.dataframe(pd.DataFrame(np.round(Bsp, 4)))
    xs = x_show if len(x_show) == n else res["x_p"]
    st.markdown(f"- **Contoh pemetaan** T(x) = Ax untuk x = `{np.round(xs, 2).tolist()}`: "
                f"`{np.round(A @ xs, 4).tolist()}`")

with t7:
    st.caption(f"Tugas 7: {TASKS[6][1]}")
    Pm, L, U = lu(A)
    st.write("**Verifikasi A = P·L·U:**", bool(np.allclose(Pm @ L @ U, A)))
    c1, c2 = st.columns(2)
    c1.write("**L**")
    c1.dataframe(pd.DataFrame(np.round(L, 4)))
    c2.write("**U**")
    c2.dataframe(pd.DataFrame(np.round(U, 4)))
    zero_piv = [i + 1 for i, v in enumerate(np.diag(U)) if abs(v) < 1e-9]
    st.markdown(f"- **Pivot nol** pada U: {', '.join(f'U{i},{i}' for i in zero_piv) or 'tidak ada'}")
    sv = np.linalg.svd(A, compute_uv=False)
    st.markdown(f"- **Nilai singular** σᵢ = `{np.round(sv, 4).tolist()}`")
    nnz = int(np.count_nonzero(A))
    total = A.size
    zeros = total - nnz
    dense_bytes = total * 8
    csr_bytes = nnz * 8 + nnz * 4 + (A.shape[0] + 1) * 4
    st.markdown(f"- **Sparsitas**: {zeros} dari {total} elemen bernilai nol "
                f"({zeros / total * 100:.1f}%).")
    st.markdown(f"- **Ukuran penyimpanan** (perkiraan, 8 byte per nilai): dense = {dense_bytes} byte, "
                f"format sparse CSR ≈ {csr_bytes} byte.")
