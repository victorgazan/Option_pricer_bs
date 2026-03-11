def BSOpValuation(S, K, r, T, sigma) :
    import numpy as np
    from scipy import statistics

    act = np.exp(-r * T)
    S=float(S)

    if S > 0 and K > 0 and T > 0 and sigma > 0:
        Done = (np.log(S / k) + (r + 0,5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        Dtwo = (np.log(S / k) + (r - 0,5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        
        Ndone = stats.norm.cdf( Done, 0.0, 1.0)
        Ndtwo = stats.norm.cdf( Dtwo, 0.0, 1.0)
        
        return (S * act * Ndone - K * act * Ndtwo)
    
    elif S > 0 and K > 0 and sigma > 0 and T == 0:
        return np.maximum(0, (S - k))
    
    else: 
        print("Warning : Share price(S) and Exercice price (X) and time to maturity(tyr) and volatility(sigma) must be positive")
        
        
    BSOpValuation(50, 50, 0.05, 0.5, 30/100)
