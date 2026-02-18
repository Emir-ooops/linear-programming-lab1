import numpy as np

EPS = 1e-9  # допустимая числовая погрешность


def parse_lp(path: str):
    """
    Чтение задачи ЛП из текстового файла.
    """
    lines = []
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            s = raw.strip()
            if not s or s.startswith("#"):
                continue
            lines.append(s)

    sense = lines[0].lower()
    c = np.array([float(x) for x in lines[1].split()], dtype=float)

    A = []
    rel = []
    b = []

    for ln in lines[2:]:
        parts = ln.split()
        relation = parts[-2]
        rhs = float(parts[-1])
        coeffs = [float(x) for x in parts[:-2]]

        A.append(coeffs)
        rel.append(relation)
        b.append(rhs)

    return sense, c, np.array(A, dtype=float), rel, np.array(b, dtype=float)


def build_two_phase_tableau(c, A, rel, b, sense="max"):
    """
    Построение симплекс-таблицы для двухфазного метода.
    """
    m, n = A.shape

    A2 = A.copy()
    b2 = b.copy()
    rel2 = rel.copy()

    for i in range(m):
        if b2[i] < -EPS:
            A2[i] *= -1
            b2[i] *= -1
            if rel2[i] == "<=":
                rel2[i] = ">="
            elif rel2[i] == ">=":
                rel2[i] = "<="

    slack = surplus = art = 0

    for r in rel2:
        if r == "<=":
            slack += 1
        elif r == ">=":
            surplus += 1
            art += 1
        elif r == "=":
            art += 1

    total_vars = n + slack + surplus + art
    M = np.zeros((m, total_vars))
    M[:, :n] = A2

    basis = [-1] * m
    artificial_indices = []

    slack_col = n
    surplus_col = n + slack
    art_col = n + slack + surplus

    si = ti = ai = 0

    for i in range(m):
        if rel2[i] == "<=":
            M[i, slack_col + si] = 1
            basis[i] = slack_col + si
            si += 1
        elif rel2[i] == ">=":
            M[i, surplus_col + ti] = -1
            M[i, art_col + ai] = 1
            basis[i] = art_col + ai
            artificial_indices.append(art_col + ai)
            ti += 1
            ai += 1
        elif rel2[i] == "=":
            M[i, art_col + ai] = 1
            basis[i] = art_col + ai
            artificial_indices.append(art_col + ai)
            ai += 1

    tableau = np.zeros((m + 1, total_vars + 1))
    tableau[1:, :-1] = M
    tableau[1:, -1] = b2

    # Фаза I
    c_phase1 = np.zeros(total_vars)
    for idx in artificial_indices:
        c_phase1[idx] = -1

    tableau[0, :-1] = -c_phase1

    for i in range(m):
        bi = basis[i]
        cb = c_phase1[bi]
        if abs(cb) > EPS:
            tableau[0] += cb * tableau[i + 1]

    if sense == "min":
        c2 = -c.copy()
    else:
        c2 = c.copy()

    c_phase2 = np.zeros(total_vars)
    c_phase2[:n] = c2

    return tableau, basis, artificial_indices, c_phase2, n


def pivot(tableau, basis, row, col):
    """
    Симплекс-поворот.
    """
    tableau[row] /= tableau[row, col]
    for r in range(tableau.shape[0]):
        if r != row:
            tableau[r] -= tableau[r, col] * tableau[row]
    basis[row - 1] = col


def choose_entering(tableau):
    """
    Выбор входящей переменной.
    """
    row0 = tableau[0, :-1]
    min_val = np.min(row0)
    if min_val >= -EPS:
        return None
    return int(np.argmin(row0))


def choose_leaving(tableau, col):
    """
    Выбор выходящей переменной.
    """
    ratios = []
    for i in range(1, tableau.shape[0]):
        if tableau[i, col] > EPS:
            ratios.append((tableau[i, -1] / tableau[i, col], i))
    if not ratios:
        return None
    ratios.sort()
    return ratios[0][1]


def simplex(tableau, basis):
    """
    Основной цикл симплекс-метода.
    """
    while True:
        col = choose_entering(tableau)
        if col is None:
            return "optimal"
        row = choose_leaving(tableau, col)
        if row is None:
            return "unbounded"
        pivot(tableau, basis, row, col)


def extract_solution(tableau, basis, n_vars):
    """
    Извлечение решения из таблицы.
    """
    x = np.zeros(n_vars)
    for i, bi in enumerate(basis):
        if 0 <= bi < n_vars:
            x[bi] = tableau[i + 1, -1]
    return x, tableau[0, -1]


def remove_artificial_variables(tableau, basis, artificial_indices):
    """
    Удаление искусственных переменных.
    """
    art_set = set(artificial_indices)
    m = tableau.shape[0] - 1

    for i in range(m):
        if basis[i] in art_set:
            row = i + 1
            for j in range(tableau.shape[1] - 1):
                if j not in art_set and abs(tableau[row, j]) > EPS:
                    pivot(tableau, basis, row, j)
                    break

    for col in sorted(artificial_indices, reverse=True):
        tableau = np.delete(tableau, col, axis=1)
        for i in range(len(basis)):
            if basis[i] > col:
                basis[i] -= 1

    return tableau, basis


def solve_lp_arrays(sense, c, A, rel, b):
    """
    Решение ЗЛП из массивов.
    """
    tableau, basis, artificial_indices, c_phase2, n_original = \
        build_two_phase_tableau(c, A, rel, b, sense)

    status1 = simplex(tableau, basis)
    if tableau[0, -1] < -EPS:
        return {"status": "infeasible"}

    tableau, basis = remove_artificial_variables(tableau, basis, artificial_indices)

    tableau[0] = 0
    ncols = tableau.shape[1] - 1
    tableau[0, :ncols] = -c_phase2[:ncols]

    for i, bi in enumerate(basis):
        if bi >= 0:
            tableau[0] += c_phase2[bi] * tableau[i + 1]

    status2 = simplex(tableau, basis)
    if status2 == "unbounded":
        return {"status": "unbounded"}

    x, z = extract_solution(tableau, basis, ncols)
    if sense == "min":
        z = -z

    return {"status": "optimal", "x": x[:n_original], "z": z}


def solve_lp(path):
    sense, c, A, rel, b = parse_lp(path)
    return solve_lp_arrays(sense, c, A, rel, b)


def build_dual_general(sense: str, c: np.ndarray, A: np.ndarray, rel: list, b: np.ndarray):
    """
    Строит двойственную задачу для случая, когда в прямой задаче x >= 0.

    Поддерживаются ограничения <=, =, >= в прямой задаче.
    Для двойственных переменных учитываются:
      - (primal max)  <= -> y >= 0
      - (primal max)  >= -> y <= 0  (замена y = -y')
      - (primal max)   = -> y свободна (замена y = y+ - y-)

    Для primal min знаки меняются зеркально.

    Возвращает:
      dual_sense, c_dual, A_dual, rel_dual, b_dual, y_map
    где y_map нужен для восстановления исходных y.
    """
    m, n = A.shape

    if sense == "max":
        dual_sense = "min"
        dual_rel = ">="   # A^T y >= c (так как x >= 0)
    elif sense == "min":
        dual_sense = "max"
        dual_rel = "<="   # A^T y <= c (так как x >= 0)
    else:
        raise ValueError("sense должен быть 'max' или 'min'")

    # y_map описывает, как восстановить y из набора неотрицательных переменных
    # ("pos", idx) -> y = +v_idx
    # ("neg", idx) -> y = -v_idx
    # ("free", idxp, idxn) -> y = v_idxp - v_idxn
    y_map = []
    var_count = 0

    for i in range(m):
        r = rel[i]
        if r == "=":
            y_map.append(("free", var_count, var_count + 1))
            var_count += 2
        else:
            if sense == "max":
                if r == "<=":
                    y_map.append(("pos", var_count))   # y >= 0
                    var_count += 1
                elif r == ">=":
                    y_map.append(("neg", var_count))   # y <= 0 => y = -y'
                    var_count += 1
                else:
                    raise ValueError("Неизвестный знак ограничения")
            else:
                # sense == "min"
                if r == "<=":
                    y_map.append(("neg", var_count))   # y <= 0
                    var_count += 1
                elif r == ">=":
                    y_map.append(("pos", var_count))   # y >= 0
                    var_count += 1
                else:
                    raise ValueError("Неизвестный знак ограничения")

    # Целевая функция dual: b^T y (с учётом замен)
    c_dual = np.zeros(var_count, dtype=float)
    for i in range(m):
        info = y_map[i]
        if info[0] == "pos":
            c_dual[info[1]] = b[i]
        elif info[0] == "neg":
            c_dual[info[1]] = -b[i]
        else:  # free
            idxp, idxn = info[1], info[2]
            c_dual[idxp] = b[i]
            c_dual[idxn] = -b[i]

    # Ограничения dual: A^T y >= c (или <= c), с учётом замен
    A_dual = np.zeros((n, var_count), dtype=float)
    for j in range(n):
        for i in range(m):
            aij = A[i, j]
            info = y_map[i]
            if info[0] == "pos":
                A_dual[j, info[1]] += aij
            elif info[0] == "neg":
                A_dual[j, info[1]] += -aij
            else:  # free
                idxp, idxn = info[1], info[2]
                A_dual[j, idxp] += aij
                A_dual[j, idxn] += -aij

    b_dual = c.copy()
    rel_dual = [dual_rel] * n

    return dual_sense, c_dual, A_dual, rel_dual, b_dual, y_map


def recover_dual_y(y_nonneg: np.ndarray, y_map: list):
    """Восстанавливает исходные y по описанию y_map."""
    y = np.zeros(len(y_map), dtype=float)
    for i, info in enumerate(y_map):
        if info[0] == "pos":
            y[i] = y_nonneg[info[1]]
        elif info[0] == "neg":
            y[i] = -y_nonneg[info[1]]
        else:
            y[i] = y_nonneg[info[1]] - y_nonneg[info[2]]
    return y



if __name__ == "__main__":

    primal = solve_lp("lp.txt")

    print("PRIMAL PROBLEM")
    if primal["status"] == "optimal":
        for i, val in enumerate(primal["x"], start=1):
            print(f"x{i} = {val:.6f}")
        print("Z =", primal["z"])
    else:
        print(primal)

    sense, c, A, rel, b = parse_lp("lp.txt")

dual_sense, c_dual, A_dual, rel_dual, b_dual, y_map = build_dual_general(
    sense, c, A, rel, b
)

dual = solve_lp_arrays(dual_sense, c_dual, A_dual, rel_dual, b_dual)

print("\nDUAL PROBLEM")
if dual["status"] == "optimal":
    y_nonneg = dual["x"]
    y = recover_dual_y(y_nonneg, y_map)

    for i, val in enumerate(y, start=1):
        print(f"y{i} = {val:.6f}")
    print("W =", float(dual["z"]))
else:
    print(dual)

