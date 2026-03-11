# J'importe les bibliothèques nécessaires
# NumPy pour les calculs numériques (log, exp, racines) et tableaux
# SciPy.stats.norm pour la loi normale et la fonction de répartition (cdf N(.) et pdf n(.))
# Matplotlib pour les graphiques

import numpy as np
from scipy.stats import norm
import matplotlib.pyplot as plt


""""
Je vais séparer le calcul de D1 + D2 et du prix du call : ce sera plus simple pour après 
(on utilisera directement les valeurs plutôt que de réécrire la formule X fois)
"""
def _d1_d2(S, K, r, T, sigma):

    """
    Je défini une fonction pour calculer d1 et d2 avec mes variables 
    Je défini S avec asarray (tableau numpy) car c'est une liste de prix possible et non juste un nombre & 
    c'est mieux pour créer un graphique après
    Donc S accepte scalaire ou numpy array.

    """
    S = np.asarray(S, dtype=float)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
    d2 = d1 - sigma * np.sqrt(T)
    return d1, d2


def call_bs_price(S, K, r, T, sigma):
    """
    Je défini ma fonction pour le calcul du prix du call avec les mêmes variables
    Donc -> S retourne un scalaire si S est scalaire, ou un array si S est un array.
    Ensutie, on va créer des cas particuliers : 
    si T = 0 donc on arrive a échéance 
    si sigma = 0 -> prévoir une exception car sinon pas possible de calculer (diviser par 0)
    """
    S = np.asarray(S, dtype=float)

    # Cas : On arrive à échéance
    if T == 0:
        # À l'échéance, le prix = payoff
        return np.maximum(S - K, 0.0)
    if sigma == 0:
        # Si simga 0 il n'y a pas d'incertitude → payoff certain actualisé du strike
        return np.maximum(S - K * np.exp(-r * T), 0.0)

    # Tout les cas normaux :
    d1, d2 = _d1_d2(S, K, r, T, sigma)
    # Formule du prix du call vu en cours : S * N(d1) - K * e^{-rT} * N(d2)
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)

def put_bs_price(S, K, r, T, sigma):
    """
    Prix du put européen=SANS dividendes)
    Calculé par parité call–put : P = C - S + K e^{-rT}.
    Accepte S scalaire ou array.
    """
    S = np.asarray(S, float)
    call = call_bs_price(S, K, r, T, sigma)
    return call - S + K * np.exp(-r * T)


"""
Ensuite je vais définir une fonction pour calculer les grecques avec les mêmes variables 

"""

def call_bs_greeks(S, K, r, T, sigma):
    """
    Calcul du Gamma, Vega, Theta, Rho pour un call européen.
    - Gamma : courbure (variation du Delta)
    - Vega  : sensibilité à la volatilité (par point de volatilité "absolu", ex 0.01 = 1 pt)
    - Theta : érosion temporelle (par an)
    - Rho   : sensibilité au taux (par 1 de taux, ex +0.01)
    Retourne un dictionnaire avec des scalaires (si S scalaire) ou des arrays (si S array).
    Remarque : si T==0 ou sigma==0, on renvoie des valeurs limites simples (0) pour rester stable.
    """
    S = np.asarray(S, dtype=float)

    # Cas particuliers : renvoyer 0 pour rester stable numériquement.
    
    if T == 0 or sigma == 0:
        zeros = np.zeros_like(S, dtype=float)
        return {
            "gamma": zeros,
            "vega": zeros,
            "theta": zeros,
            "rho":   zeros,
        }

    # Les cas normaux :
    d1, d2 = _d1_d2(S, K, r, T, sigma)
    n_d1 = norm.pdf(d1)  # densité normale en d1 : n(d1)    n minuscule -> densité : Probability Density Function
    N_d2 = norm.cdf(d2)  # répartition normale en d2 : N(d2)    N majusucle -> fonction de répartition : Cumulative Distribution Function

    # Gamma est toujours positif : n(d1) / (S * sigma * sqrt(T))
    gamma = n_d1 / (S * sigma * np.sqrt(T))

    # Vega : S * sqrt(T) * n(d1)
    # -> "par 1.00 de volatilité". Pour 1 point de vol (0.01), vega_point = vega * 0.01
    vega = S * np.sqrt(T) * n_d1

    # Theta (par an) : -S * n(d1) * sigma / (2*sqrt(T)) - r*K*e^{-rT} * N(d2)
    theta = - (S * n_d1 * sigma) / (2.0 * np.sqrt(T)) - r * K * np.exp(-r * T) * N_d2

    # Rho : K * T * e^{-rT} * N(d2)
    rho = K * T * np.exp(-r * T) * N_d2

    return {
        "gamma": gamma,
        "vega": vega,
        "theta": theta,
        "rho":   rho,
    }


"""
Cette partie est obligée pour faire tourner le script sinon il ne se lance pas

"""
if __name__ == "__main__":
    print("Starting Black-Scholes valuation with Greeks...\n")

    # Paramètres de ma fonction a modifier pour chaque situation

    S0   = 50.0
    K    = 50.0
    r    = 0.05
    T    = 0.5
    sigma= 0.3

    # Ici je vais isoler S0 pour afficher D1 et D2 car sinon ils seraient sous forme de tableau Numpy
    # d1/d2 pour interprétation (Delta via N(d1), proba risque-neutre via N(d2))
    # Donc on recalcule d1/d2 juste pour un affichage propre (scalaire)

    d1_0, d2_0 = _d1_d2(S0, K, r, T, sigma)
    call_price0 = call_bs_price(S0, K, r, T, sigma)
    greeks0    = call_bs_greeks(S0, K, r, T, sigma)
    put_price0 = put_bs_price(S0, K, r, T, sigma)

    """
    Petit rappel d'affichage :
    .2f = affichage 2 décimales -> floatant
    .4f = affichage 4 décimales -> floatant 
    .2% = affichage sous forme de pourcentage avec 2 décimales 

    """

    # Affichage des paramètres et des résultats

    print(f"Variables | S = {S0:.2f}   K = {K:.2f}   r = {r:.2%}   T = {T:.2f} an   sigma = {sigma:.2%}")

    print(f"d1 = {d1_0:.4f}   d2 = {d2_0:.4f}   N(d1) = {norm.cdf(d1_0):.4f}   N(d2) = {norm.cdf(d2_0):.4f}")
    print(f"Call Option Price = {call_price0:.4f}\n")

    # vérification de la parité call–put
    put_price0 = put_bs_price(S0, K, r, T, sigma)

    lhs = call_price0 - put_price0            # C - P
    rhs = S0 - K * np.exp(-r * T)             # S - K e^{-rT}
    gap = lhs - rhs                           # écart absolu
    rel = abs(gap) / max(1e-12, abs(rhs))     # écart relatif sécurisé

    # Je tolère une erreur de 0,00000001
    TOL = 1e-8
    print(f"Put Option Price = {put_price0:.4f}")
    print(f"Parité call–put : C - P = {lhs:.6f}   |   S - K e^(-rT) = {rhs:.6f}")
    print(f"Écart (abs) = {gap:.2e}   Écart (rel) = {rel:.2e}")

    if abs(gap) <= TOL:
        print(" -> Parité respectée (dans la tolérance numérique).\n")
    else:
        print(" -> Parité NON respectée (au-delà de la tolérance). Vérifie les paramètres/arrondis.\n")


    # Delta (on le calcule clairement pour l'affichage)
    delta0 = norm.cdf(d1_0)
    print("Greeks :")
    print(f"Delta = {delta0:.4f}    # Variation du call pour +1.00 sur S (≈ probabilité risque-neutre d'exercer)")

    print(f"Gamma = {greeks0['gamma']:.6f}   # Variation du Delta pour +1.00 sur S (courbure)")

    # Vega : par 1.00 de vol puis par 1 point de vol (0.01)
    vega_par_100 = greeks0['vega']                 # par 1.00 de vol (ex: de 0.30 à 1.30)
    vega_par_point = greeks0['vega'] * 0.01        # par 1 point de vol (0.01 = 1%)
    print(f"Vega  = {vega_par_100:.4f} par 1.00 de vol   ({vega_par_point:.4f} par +1% de vol)")

    # Theta : par an + par jour
    theta_par_an = greeks0['theta']
    theta_par_jour = theta_par_an / 365.0
    print(f"Theta = {theta_par_an:.4f} par an   ({theta_par_jour:.6f} par jour)   # Érosion de la valeur temps")

    # Rho : par 1.00 de taux puis par 1 point de taux (0.01)
    rho_par_100 = greeks0['rho']                   # par +1.00 de taux (ex: 5% -> 105%)
    rho_par_point = greeks0['rho'] * 0.01          # par +1 point de taux (0.01 = +1%)
    print(f"Rho   = {rho_par_100:.4f} par +1.00 de taux   ({rho_par_point:.4f} par +1% de taux)")

    # J'ai voulu print une intepretation des grecques a la fin du calcul pour pouvoir utiliser ces données
    
    print("\n--- Interprétation des Greeks ---")
    print(f"• Delta ({delta0:.2f}) : mesure la sensibilité immédiate du call à une variation du sous-jacent.")
    print("  → Si S augmente de 1 €, le prix du call augmente d’environ Delta euros.")
    print("  → Également interprété comme la probabilité risque-neutre d’être dans la monnaie à l’échéance.\n")

    print(f"• Gamma ({greeks0['gamma']:.6f}) : indique comment le Delta évolue quand le sous-jacent bouge.")
    print("  → Un Gamma élevé signifie que le Delta varie vite : la couverture doit être ajustée fréquemment.")
    print("  → Il atteint généralement son maximum lorsque S ≈ K (option at-the-money).\n")

    print(f"• Vega ({greeks0['vega']:.4f}) : mesure la sensibilité du call à la volatilité du sous-jacent.")
    print("  → Si la volatilité implicite augmente de 1 point (0.01), le call gagne environ Vega × 0.01 euros.")
    print("  → Un Vega élevé indique que l’option est très sensible aux anticipations de marché.\n")

    print(f"• Theta ({greeks0['theta']:.4f} par an) : mesure la sensibilité du call au passage du temps.")
    print("  → Généralement négatif : chaque jour qui passe, la valeur temps diminue.")
    print("  → Le Theta est plus fort pour les options proches du strike et proches de l’échéance.\n")

    print(f"• Rho ({greeks0['rho']:.4f}) : mesure la sensibilité du call à une variation du taux d’intérêt.")
    print("  → Si le taux sans risque augmente de 1 point (0.01), le call gagne environ Rho × 0.01 euros.")
    print("  → Impact souvent faible sur les maturités courtes, mais important pour les options longues.\n")

    print("--- Fin du reporting ---")


    # Partie graphique : Courbe du prix du call en fonction de S

    # J'ai réfléchi a une option pour que le graphique s'adapte toujours au prix de mon action : 
    # Je vais donc créer un spread pour la borne inférieur et supérieur de l'axe des abscisses (Le prix)

    # Valeur du spread a changer pour tout les graphiques si je veux ajuster ma grille d'abscisse
    spread = 0.5
    S_grid = np.linspace((1 - spread) * S0, (1 + spread) * S0, 300)  # grille de S pour le tracé avec 300 valeurs
    prices = call_bs_price(S_grid, K, r, T, sigma)                  # J'ai créer un vecteur pour calculer le prix pour chaque S

    """"
    Ici je créé un graphique avec le call et le put sur le meme graphique pour comparé et voir le sentiment de marché
    L'alpha représente uniquemement l'opacité des courbes pour la visibilité 
    Je renomme les call et put pour éviter de tout réécrire
    """

    call_curve = call_bs_price(S_grid, K, r, T, sigma)
    put_curve  = put_bs_price(S_grid,  K, r, T, sigma)

    plt.figure()
    plt.plot(S_grid, call_curve, label="Call (BS)")
    plt.plot(S_grid, put_curve,  label="Put  (BS)")
    plt.axvline(S0, linestyle="--", alpha=0.6, label="Spot S0")
    plt.axvline(K,  linestyle=":",  alpha=0.7, label="Strike K")
    plt.title("Call & Put vs Underlying Price S (Black–Scholes, q=0)")
    plt.xlabel("Underlying Price S")
    plt.ylabel("Option Value")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # Maintenant je vais créer un graphique pour chaque grecque
    # Grille de prix du sous-jacent avec 400 valeurs cette fois pour plus de précision 
    S_grid = np.linspace((1 - spread) * S0, (1 + spread) * S0, 400)      # grille de S pour le tracé avec 400 valeurs

    # Calcul des Greeks pour toute la grille
    greeks = call_bs_greeks(S_grid, K, r, T, sigma)
    gamma = greeks["gamma"]
    vega  = greeks["vega"]              # par 1.00 de volatilité (ex: 0.01 = 1 point)
    theta = greeks["theta"]             # par an
    rho   = greeks["rho"]               # par 1.00 de taux (ex: 0.01 = +1 point)

    # 1) Gamma vs S
    plt.figure()
    plt.plot(S_grid, gamma, label="Gamma")
    plt.axvline(K, linestyle="--", alpha=0.7, label="Strike K")
    plt.title("Gamma vs Underlying Price S")
    plt.xlabel("Underlying Price S")
    plt.ylabel("Gamma")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 2) Vega vs S
    plt.figure()
    plt.plot(S_grid, vega, label="Vega")
    plt.axvline(K, linestyle="--", alpha=0.7, label="Strike K")
    plt.title("Vega vs Underlying Price S (per 1.00 vol)")
    plt.xlabel("Underlying Price S")
    plt.ylabel("Vega")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 3) Theta vs S
    plt.figure()
    plt.plot(S_grid, theta, label="Theta (per year)")
    plt.axvline(K, linestyle="--", alpha=0.7, label="Strike K")
    plt.title("Theta vs Underlying Price S (per year)")
    plt.xlabel("Underlying Price S")
    plt.ylabel("Theta")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    # 4) Rho vs S
    plt.figure()
    plt.plot(S_grid, rho, label="Rho")
    plt.axvline(K, linestyle="--", alpha=0.7, label="Strike K")
    plt.title("Rho vs Underlying Price S (per +1.00 in rate)")
    plt.xlabel("Underlying Price S")
    plt.ylabel("Rho")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.show()

    """
    Interpretation des graphiques :
    Gamma : pic autour de 𝑆 ≈ 𝐾 → c’est là que Delta change le plus vite (couverture la plus délicate).

    Vega : maximum près du strike → la valeur de l’option est la plus sensible à la volatilité quand elle est at-the-money.

    Theta : souvent négatif (le temps érode la valeur) et plus “coûteux” près du strike.

    Rho : pour un call, en général positif (plus le taux monte, plus le call vaut).

    """