import sympy as sp
import math

# ===================================================================
# FUNÇÃO 1: Relação de Recorrência (Ponto Ordinário)
# ===================================================================
def encontrar_recorrencia_ponto_ordinario(P_str, Q_str, R_str, x0_val):
    x = sp.Symbol('x')
    k = sp.Symbol('k', integer=True, nonnegative=True)
    a = sp.IndexedBase('a')
    u = sp.Symbol('u')
    try:
        P_expr, Q_expr, R_expr = map(sp.sympify, [P_str, Q_str, R_str])
    except sp.SympifyError as e:
        print(f"Erro: {e}"); return None, None
    P_u = sp.Poly(P_expr.subs(x, u + x0_val), u)
    Q_u = sp.Poly(Q_expr.subs(x, u + x0_val), u)
    R_u = sp.Poly(R_expr.subs(x, u + x0_val), u)
    termo_y = sum(R_u.coeff_monomial(u**i) * a[k - i] for i in range(R_u.degree() + 1))
    termo_y1 = sum(Q_u.coeff_monomial(u**i) * (k - i + 1) * a[k - i + 1] for i in range(Q_u.degree() + 1))
    termo_y2 = sum(P_u.coeff_monomial(u**i) * (k - i + 2) * (k - i + 1) * a[k - i + 2] for i in range(P_u.degree() + 1))
    coef_geral = termo_y2 + termo_y1 + termo_y
    indices = [idx for sym in coef_geral.free_symbols if isinstance(sym, sp.Indexed) for idx in sym.indices]
    if not indices: return None, None
    ordem_max_expr = max(indices, key=lambda i: sp.sympify(i).as_ordered_factors()[0])
    termo_recorrencia = sp.solve(coef_geral, a[ordem_max_expr])
    if not termo_recorrencia: return None, None
    recorrencia_final = sp.Eq(a[ordem_max_expr], termo_recorrencia[0])
    return recorrencia_final, k

# ===================================================================
# FUNÇÃO 2: Equação Indicial e Recorrência (Frobenius)
# ===================================================================
def encontrar_frobenius(P_str, Q_str, R_str, x0_val):
    x, r, u = sp.symbols('x r u')
    k = sp.Symbol('k', integer=True, nonnegative=True)
    a = sp.IndexedBase('a')
    try:
        P_expr, Q_expr, R_expr = map(sp.sympify, [P_str, Q_str, R_str])
    except sp.SympifyError as e:
        print(f"Erro: {e}"); return None, None, None, None
    P_u = P_expr.subs(x, u + x0_val)
    Q_u = Q_expr.subs(x, u + x0_val)
    R_u = R_expr.subs(x, u + x0_val)
    y_frobenius = sum(a[k] * u**(k+r) for k in range(8))
    y_d1, y_d2 = sp.diff(y_frobenius, u), sp.diff(y_frobenius, u, 2)
    edo_expr = sp.expand(P_u * y_d2 + Q_u * y_d1 + R_u * y_frobenius)
    indicial_poly = sp.limit(edo_expr / (u**r), u, 0)
    eq_indicial = sp.Eq(indicial_poly.subs(a[0], 1).subs(k,0), 0)
    P_u_poly, Q_u_poly, R_u_poly = sp.Poly(P_u, u), sp.Poly(Q_u, u), sp.Poly(R_u, u)
    rec_y = sum(R_u_poly.coeff_monomial(u**i) * a[k - i] for i in range(R_u_poly.degree() + 1))
    rec_y1 = sum(Q_u_poly.coeff_monomial(u**i) * a[k - i + 1] * (k - i + 1 + r) for i in range(Q_u_poly.degree() + 1))
    rec_y2 = sum(P_u_poly.coeff_monomial(u**i) * a[k - i + 2] * (k - i + 2 + r) * (k - i + 1 + r) for i in range(P_u_poly.degree() + 1))
    coef_geral = sp.simplify(rec_y + rec_y1 + rec_y2)
    indices = [idx for sym in coef_geral.free_symbols if isinstance(sym, sp.Indexed) for idx in sym.indices]
    if not indices: return eq_indicial, None, None, None
    ordem_max_expr = max(indices, key=lambda i: sp.sympify(i).as_ordered_factors()[0])
    termo_recorrencia = sp.solve(coef_geral, a[ordem_max_expr])
    if not termo_recorrencia: return eq_indicial, None, None, None
    recorrencia_final = sp.Eq(a[ordem_max_expr], termo_recorrencia[0])
    return eq_indicial, recorrencia_final, k, r

# ===================================================================
# FUNÇÃO 3: Resolver Ponto Ordinário
# ===================================================================
def resolver_com_recorrencia_ordinario(relacao_recorrencia, k_sym, x0_val):
    print("\n--- Geração dos Termos da Solução ---")
    formula_recorrencia = relacao_recorrencia.rhs
    try:
        a0, a1 = sp.symbols("a0 a1")
        N = int(input("Quantos termos da série você quer gerar? "))
        if N < 0: raise ValueError("Número de termos negativo.")
    except ValueError as e:
        print(f"Entrada inválida: {e}"); return
    coeficientes = [sp.sympify(0)] * N
    if N > 0: coeficientes[0] = a0
    if N > 1: coeficientes[1] = a1
    ordem_max_expr = relacao_recorrencia.lhs.indices[0]
    offset = int(sp.simplify(ordem_max_expr - k_sym))
    for k_val in range(N - offset):
        mapa = {k_sym: k_val}
        indices_necessarios = [idx for sym in formula_recorrencia.free_symbols if isinstance(sym, sp.Indexed) for idx in sym.indices]
        for idx_expr in indices_necessarios:
            idx_num = int(idx_expr.subs(k_sym, k_val))
            if 0 <= idx_num < len(coeficientes):
                mapa[sp.IndexedBase('a')[idx_expr]] = coeficientes[idx_num]
            else:
                mapa[sp.IndexedBase('a')[idx_expr]] = 0
        valor_calc = formula_recorrencia.subs(mapa)
        coeficientes[k_val + offset] = sp.simplify(valor_calc)
    solucao_str = construir_solucao_string_simbolica(coeficientes, x0_val)
    print("\n--- Solução Final ---")
    print(f"y(x) ≈ {solucao_str}")

# ===================================================================
# FUNÇÃO 4: Resolver Frobenius y1 e y2
# ===================================================================
def resolver_com_frobenius_y1_y2(indicial, recorrencia, k_sym, r_sym, x0_val):
    raizes = sp.solve(indicial, r_sym)
    if not raizes:
        print("Não foi possível encontrar raízes da equação indicial."); return

    # Garante duas raízes
    if len(raizes) == 1:
        r1 = r2 = raizes[0]  # raiz repetida
    else:
        r1, r2 = sorted(raizes)

    print("\n--- Análise das Raízes ---")
    print(f"Raízes: r1 = {r1}, r2 = {r2}")

    try:
        N = int(input("Quantos termos da série você quer gerar? "))
        if N < 0: raise ValueError
    except ValueError:
        print("Entrada inválida."); return

    # --- Primeira solução ---
    coef_y1 = calcular_serie_frobenius(recorrencia, k_sym, r_sym, r2, N)
    sol_y1 = construir_solucao_string_numerica(coef_y1, x0_val, r2)
    print("\n--- Primeira Solução y1 ---")
    print(f"y1(x) ≈ {sol_y1}")

    # --- Segunda solução ---
    if sp.simplify(r1 - r2) == 0:
        # raiz repetida
        coef_b = [0.0] * N
        for n in range(1, N):
            soma = sum(1.0 / (k + r1) for k in range(1, n+1))
            coef_b[n] = coef_y1[n] * soma
        sol_y2_serie = construir_solucao_string_numerica(coef_b, x0_val, None)
        sol_y2 = f"{sol_y1} * ln(x) + {sol_y2_serie}"
        print("\n--- Segunda Solução y2 (raízes repetidas) ---")
        print(f"y2(x) ≈ {sol_y2}")
    else:
        # raízes diferentes
        coef_y2 = calcular_serie_frobenius(recorrencia, k_sym, r_sym, r1, N)
        sol_y2 = construir_solucao_string_numerica(coef_y2, x0_val, r1)
        print("\n--- Segunda Solução y2 ---")
        print(f"y2(x) ≈ {sol_y2}")

# ===================================================================
# FUNÇÃO AUXILIAR: Calcula série de Frobenius
# ===================================================================
def calcular_serie_frobenius(recorrencia, k_sym, r_sym, r_val, N, a0=1.0):
    formula_com_r = recorrencia.rhs.subs(r_sym, r_val)
    coeficientes = [0.0]*N
    coeficientes[0] = a0
    ordem_max_expr = recorrencia.lhs.indices[0]
    offset = int(sp.simplify(ordem_max_expr - k_sym))
    for i_alvo in range(1, N):
        k_val = i_alvo - offset
        if k_val < 0: continue
        mapa = {k_sym: k_val}
        for sym in formula_com_r.free_symbols:
            if isinstance(sym, sp.Indexed):
                idx_num = int(sym.indices[0].subs(k_sym, k_val))
                if 0 <= idx_num < len(coeficientes):
                    mapa[sym] = coeficientes[idx_num]
                else:
                    mapa[sym] = 0.0
        try:
            valor_calc = formula_com_r.subs(mapa)
            coeficientes[i_alvo] = float(valor_calc)
        except ZeroDivisionError:
            coeficientes[i_alvo] = 0.0
    return coeficientes

# ===================================================================
# FUNÇÕES AUXILIARES: Monta soluções em string
# ===================================================================
def construir_solucao_string_simbolica(coef, x0_val):
    termos = []
    for n, an in enumerate(coef):
        an_s = sp.simplify(an)
        if an_s == 0: continue
        sinal, termo_atual = "", ""
        num_part, expr_part = an_s.as_coeff_Mul()
        if num_part < 0:
            sinal, an_s = "- ", -an_s
        elif termos:
            sinal = "+ "
        if an_s == 1 and n>0:
            coef_str = ""
        else:
            coef_str = f"({an_s})" if isinstance(an_s, sp.Add) else str(an_s)
        if n==0:
            termo_atual = f"{sinal}{coef_str}"
        else:
            x_part = "x" if x0_val==0 else (f"(x-{x0_val})" if x0_val>0 else f"(x+{abs(x0_val)})")
            pot = f"**{n}" if n>1 else ""
            termo_atual = f"{sinal}{coef_str}*{x_part}{pot}" if coef_str else f"{sinal}{x_part}{pot}"
        termos.append(termo_atual)
    if not termos: return "0"
    resultado = " ".join(termos)
    return resultado[2:] if resultado.startswith("+ ") else resultado

def construir_solucao_string_numerica(coef, x0_val, r):
    termos = []
    r_val = float(r) if r is not None else 0.0
    for n, an in enumerate(coef):
        if abs(an) < 1e-9: continue
        sinal = " + " if an>0 else " - "
        an_abs = abs(an)
        coef_str = "" if math.isclose(an_abs,1.0) and n>0 else f"{an_abs:.4f}"
        if n==0:
            termo_atual = f"{an_abs:.4f}"
        else:
            x_part = "x" if x0_val==0 else (f"(x-{x0_val})" if x0_val>0 else f"(x+{abs(x0_val)})")
            pot = f"**{n}" if n>1 else ""
            termo_atual = f"{coef_str}*{x_part}{pot}" if coef_str else f"{x_part}{pot}"
        if not termos:
            termos.append(termo_atual.lstrip('+ ') if an>0 else f"-{termo_atual}")
        else:
            termos.append(sinal + termo_atual)
    serie = " ".join(termos).replace(" + - "," - ")
    if not serie: serie="0.0"
    fator_r = ""
    if not math.isclose(r_val,0):
        fator_r = f"x**({r_val}) * " if x0_val==0 else f"(x-{x0_val})**({r_val}) * "
    return f"{fator_r}({serie})"

# ===================================================================
# PROGRAMA PRINCIPAL
# ===================================================================
if __name__ == "__main__":
    print("Solucionador de EDO por Séries de Potências\n")
    px_str = input("Digite a função P(x): ")
    qx_str = input("Digite a função Q(x): ")
    rx_str = input("Digite a função R(x): ")
    x0_val = float(input("Digite o valor de x0: "))
    print(f"\nEDO: ({px_str})y'' + ({qx_str})y' + ({rx_str})y = 0")

    x_sym = sp.Symbol('x')
    P_sym, Q_sym, R_sym = map(sp.sympify, [px_str, qx_str, rx_str])

    # Verifica ponto ordinário ou singular
    if not sp.Eq(P_sym.subs(x_sym, x0_val), 0):
        print(f"\nx0 = {x0_val} é um PONTO ORDINÁRIO.")
        relacao, k_sym = encontrar_recorrencia_ponto_ordinario(px_str, qx_str, rx_str, x0_val)
        if relacao is not None:
            print("\nRelação de Recorrência:")
            sp.pprint(relacao, use_unicode=True)
            resolver_com_recorrencia_ordinario(relacao, k_sym, x0_val)
        else:
            print("Não foi possível encontrar a relação de recorrência.")
    else:
        print(f"\nx0 = {x0_val} é um PONTO SINGULAR.")
        if P_sym==0:
            print("P(x) não pode ser zero.")
        else:
            p_pequeno = Q_sym/P_sym
            q_pequeno = R_sym/P_sym
            lim1 = sp.limit((x_sym-x0_val)*p_pequeno, x_sym, x0_val)
            lim2 = sp.limit((x_sym-x0_val)**2*q_pequeno, x_sym, x0_val)
            if lim1.is_finite and lim2.is_finite:
                print("Ponto SINGULAR REGULAR.")
                indicial, recorrencia, k_sym, r_sym = encontrar_frobenius(px_str,qx_str,rx_str,x0_val)
                if indicial is not None and recorrencia is not None:
                    print("\nEquação Indicial:")
                    sp.pprint(indicial,use_unicode=True)
                    print("\nRelação de Recorrência:")
                    sp.pprint(recorrencia,use_unicode=True)
                    resolver_com_frobenius_y1_y2(indicial, recorrencia, k_sym, r_sym, x0_val)
                else:
                    print("Não foi possível determinar as equações características.")
            else:
                print("Ponto SINGULAR IRREGULAR. Frobenius não se aplica.")