import numpy as np

data = np.loadtxt(fname='amr_ds.csv', delimiter=',', skiprows=1)

def part1_naive_bayes(data: np.ndarray):
    try:
        from sklearn.model_selection import train_test_split
        from sklearn.naive_bayes import BernoulliNB
        from sklearn.metrics import accuracy_score

        X = data[:, [0, 1]].astype(int)  
        y = data[:, 2].astype(int)       

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.25, random_state=42, shuffle=True, stratify=y
        )

        clf = BernoulliNB()
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        acc = accuracy_score(y_test, y_pred)

        print("=== Part 1: Naïve Bayes ===")
        print(f"Accuracy on test set (75/25 split): {acc:.4f}\n")
    except Exception as e:
        print("=== Part 1: Naïve Bayes ===")
        print("scikit-learn is required for this part; continuing with the remaining parts.")
        print(f"Details: {e}\n")

eps = 1e-12  

amp_pen = np.sum((data[:, 0] == 1) & (data[:, 1] == 1))
amp_nmdr = np.sum((data[:, 0] == 1) & (data[:, 2] == 1))
pen_nmdr = np.sum((data[:, 1] == 1) & (data[:, 2] == 1))

def build_transition_matrix(amp_pen, amp_nmdr, pen_nmdr):
    a = float(amp_pen)
    b = float(amp_nmdr)
    c = float(pen_nmdr)

    row0_denom = (b + a) + eps
    row1_denom = (c + a) + eps
    row2_denom = (b + c) + eps

    P = np.array([
        [0.0,            a / row0_denom, b / row0_denom],
        [a / row1_denom, 0.0,            c / row1_denom],
        [b / row2_denom, c / row2_denom, 0.0           ],
    ], dtype=float)

    P = P / (P.sum(axis=1, keepdims=True) + eps)
    return P


def stationary_distribution(P: np.ndarray, tol: float = 1e-12, max_iter: int = 100000):
    n = P.shape[0]
    pi = np.ones(n) / n
    for _ in range(max_iter):
        new_pi = pi @ P
        if np.linalg.norm(new_pi - pi, ord=1) < tol:
            break
        pi = new_pi
    pi = pi / (pi.sum() + 1e-15)
    return pi


def viterbi_decode(P: np.ndarray, emission: dict, observations: list, pi0: np.ndarray):
    states = ['Ampicillin', 'Penicillin', 'Not_MDR']
    S = len(states)
    T = len(observations)

    idx = {s: i for i, s in enumerate(states)}
    obs_map = {'N': 0, 'I': 1}

    B = np.zeros((S, 2), dtype=float)
    B[idx['Ampicillin'], 0] = emission['Ampicillin']['N']
    B[idx['Ampicillin'], 1] = emission['Ampicillin']['I']
    B[idx['Penicillin'], 0] = emission['Penicillin']['N']
    B[idx['Penicillin'], 1] = emission['Penicillin']['I']
    B[idx['Not_MDR'],  0] = emission['Not_MDR']['N']
    B[idx['Not_MDR'],  1] = emission['Not_MDR']['I']

    neg_inf = -1e100
    logP = np.log(P + 1e-300)
    logB = np.log(B + 1e-300)
    logPi = np.log(pi0 + 1e-300)

    dp = np.full((T, S), neg_inf)
    back = np.full((T, S), -1, dtype=int)

    o0 = obs_map[observations[0]]
    dp[0, :] = logPi + logB[:, o0]

    for t in range(1, T):
        ot = obs_map[observations[t]]
        for j in range(S):
            scores = dp[t-1, :] + logP[:, j]
            best_i = int(np.argmax(scores))
            dp[t, j] = scores[best_i] + logB[j, ot]
            back[t, j] = best_i

    path = np.zeros(T, dtype=int)
    path[-1] = int(np.argmax(dp[-1, :]))
    for t in range(T-2, -1, -1):
        path[t] = back[t+1, path[t+1]]

    return [states[i] for i in path]


def main():
    part1_naive_bayes(data)

    P = build_transition_matrix(amp_pen, amp_nmdr, pen_nmdr)
    print("=== Part 2: Markov Chain ===")
    print("States order: ['Ampicillin', 'Penicillin', 'Not_MDR']")
    print("Transition Matrix P:")
    print(P, "\n")

    pi = stationary_distribution(P)
    print("=== Part 3: Stationary Distribution ===")
    for name, val in zip(['Ampicillin', 'Penicillin', 'Not_MDR'], pi):
        print(f"{name}: {val:.6f}")
    print()

    emission = {
        'Ampicillin': {'N': 0.4, 'I': 0.6},
        'Penicillin': {'N': 0.3, 'I': 0.7},
        'Not_MDR':   {'N': 0.8, 'I': 0.2},
    }
    observations = ['I', 'N', 'I']  
    states_seq = viterbi_decode(P, emission, observations, pi)

    print("=== Part 4: Viterbi Most-Probable State Sequence ===")
    print("Observations (I=Infection, N=No Infection):", observations)
    print("Most likely states:", states_seq)


if __name__ == "__main__":
    main()
