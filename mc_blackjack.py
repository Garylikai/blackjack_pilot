import numpy as np

import gymnasium as gym

from collections import defaultdict

from typing import Dict, Any

def cmp(a, b):
    return float(a > b) - float(a < b)


# 1 = Ace, 2-10 = Number cards, Jack/Queen/King = 10
deck = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10]


def draw_card(np_random):
    return int(np_random.choice(deck))


def draw_hand(np_random):
    return [draw_card(np_random), draw_card(np_random)]


def usable_ace(hand):  # Does this hand have a usable ace?
    return int(1 in hand and sum(hand) + 10 <= 21)


def sum_hand(hand):  # Return current hand total
    if usable_ace(hand):
        return sum(hand) + 10
    return sum(hand)


def is_bust(hand):  # Is this hand a bust?
    return sum_hand(hand) > 21


def score(hand):  # What is the score of this hand (0 if bust)
    return 0 if is_bust(hand) else sum_hand(hand)


def is_natural(hand):  # Is this hand a natural blackjack?
    return sorted(hand) == [1, 10]


def _hand_sum_and_usable_ace(hand):
    """
    Helper to compute both sum with and without ace counted as 11,
    and whether the hand has a usable ace.
    Returns (effective_sum, usable_ace: int)
    """
    s = sum(hand)
    if 1 in hand and s + 10 <= 21:
        return s + 10, 1
    return s, 0


class BlackjackEnv(gym.Env):
    """
    Blackjack is a card game where the goal is to beat the dealer by obtaining cards
    that sum to closer to 21 (without going over 21) than the dealers cards.

    ## Description
    The game starts with the dealer having one face up and one face down card,
    while the player has two face up cards. All cards are drawn from an infinite deck
    (i.e. with replacement).

    The card values are:
    - Face cards (Jack, Queen, King) have a point value of 10.
    - Aces can either count as 11 (called a 'usable ace') or 1.
    - Numerical cards (2-10) have a value equal to their number.

    The player has the sum of cards held. The player can request
    additional cards (hit) until they decide to stop (stick) or exceed 21 (bust,
    immediate loss).

    After the player sticks, the dealer reveals their facedown card, and draws cards
    until their sum is 17 or greater. If the dealer goes bust, the player wins.

    If neither the player nor the dealer busts, the outcome (win, lose, draw) is
    decided by whose sum is closer to 21.

    This environment corresponds to the version of the blackjack problem
    described in Example 5.1 in Reinforcement Learning: An Introduction
    by Sutton and Barto [<a href="#blackjack_ref">1</a>].

    ## Action Space
    The action shape is `(1,)` in the range `{0, 1}` indicating
    whether to stick or hit.

    - 0: Stick
    - 1: Hit

    ## Observation Space
    The observation consists of a 3-tuple containing: the player's current sum,
    the value of the dealer's one showing card (1-10 where 1 is ace),
    and whether the player holds a usable ace (0 or 1).

    The observation is returned as `(int(), int(), int())`.

    ## Starting State
    The starting state is initialised with the following values.

    | Observation               | Values         |
    |---------------------------|----------------|
    | Player current sum        |  4, 5, ..., 21 |
    | Dealer showing card value |  1, 2, ..., 10 |
    | Usable Ace                |  0, 1          |

    ## Rewards
    - win game: +1
    - lose game: -1
    - draw game: 0
    - win game with natural blackjack:
    +1.5 (if <a href="#nat">natural</a> is True)
    +1 (if <a href="#nat">natural</a> is False)

    ## Episode End
    The episode ends if the following happens:

    - Termination:
    1. The player hits and the sum of hand exceeds 21.
    2. The player sticks.

    An ace will always be counted as usable (11) unless it busts the player.

    ## Information

    No additional information is returned.

    ## Arguments

    ```python
    import gymnasium as gym
    gym.make('Blackjack-v1', natural=False, sab=False)
    ```

    <a id="nat"></a>`natural=False`: Whether to give an additional reward for
    starting with a natural blackjack, i.e. starting with an ace and ten (sum is 21).

    <a id="sab"></a>`sab=False`: Whether to follow the exact rules outlined in the book by
    Sutton and Barto. If `sab` is `True`, the keyword argument `natural` will be ignored.
    If the player achieves a natural blackjack and the dealer does not, the player
    will win (i.e. get a reward of +1). The reverse rule does not apply.
    If both the player and the dealer get a natural, it will be a draw (i.e. reward 0).

    ## References
    <a id="blackjack_ref"></a>[1] R. Sutton and A. Barto, “Reinforcement Learning:
    An Introduction” 2020. [Online]. Available: [http://www.incompleteideas.net/book/RLbook2020.pdf](http://www.incompleteideas.net/book/RLbook2020.pdf)

    ## Version History
    * v1: Fix the natural handling in Blackjack
    * v0: Initial version release
    """

    def __init__(self, seed=None, natural=False, sab=False):
        self.np_random = np.random.RandomState(seed)
        self.action_space = [0,1]  # 0 stick, 1 hit
        self.natural = natural
        self.sab = sab

        self.dealer = None
        self.player = None

    def reset(self, seed=None):
        if seed is not None:
            self.np_random.seed(seed)
        self.dealer = draw_hand(self.np_random)
        self.player = draw_hand(self.np_random)
        return self._get_obs()

    def _get_obs(self):
        player_sum, usable = _hand_sum_and_usable_ace(self.player)
        return (player_sum, self.dealer[0], usable)

    def step(self, action):
        assert action in (0,1)
        if action == 1:  # hit
            self.player.append(draw_card(self.np_random))
            if is_bust(self.player):
                return self._get_obs(), -1.0, True  # terminated
            else:
                return self._get_obs(), 0.0, False
        else:  # stick -> play out dealer
            while sum_hand(self.dealer) < 17:
                self.dealer.append(draw_card(self.np_random))
            reward = cmp(score(self.player), score(self.dealer))
            if self.sab and is_natural(self.player) and not is_natural(self.dealer):
                # Player automatically wins. Rules consistent with S&B
                reward = 1.0
            elif (
                not self.sab
                and self.natural
                and is_natural(self.player)
                and reward == 1.0
            ):
                # Natural gives extra points, but doesn't autowin. Legacy implementation
                reward = 1.5
            return self._get_obs(), reward, True


def build_hand_for_state(target_player_sum, target_usable, rng, max_trials=50000):
    """
    Attempt to construct a hand (list of card values) that yields the given
    player sum and usable_ace flag. Because the deck is infinite, we can sample
    random hands until finding a match. This is robust and simple, though not
    the most efficient. Returns None if not found in max_trials.
    """
    for _ in range(max_trials):
        # choose a random length (2..5) - many real hands will have 2 or 3 cards
        length = rng.randint(2, 5)
        hand = [draw_card(rng) for _ in range(length)]
        if sum_hand(hand) == target_player_sum and usable_ace(hand) == target_usable and not is_bust(hand):
            return hand
    return None


def valid_state(player_sum, usable):
    # In S&B environment player sums start from 4..21.
    if not (4 <= player_sum <= 21):
        return False
    # usable ace true is possible only when player_sum >= 12 (because Ace as 11 requires +10)
    if usable == 1 and player_sum < 12:
        return False
    return True


def evaluate_policy(policy: Dict[tuple, int],
                    env: BlackjackEnv,
                    n_eval_episodes: int = 10000,
                    seed: int | None = None,
                    verbose: bool = False) -> Dict[str, Any]:
    """
    Evaluate a deterministic policy in the BlackjackEnv.

    Args:
        policy: mapping state -> action (0=stick, 1=hit)
        env: an instance of BlackjackEnv (must implement reset(seed=None) -> obs, step(action) -> (obs, reward, done))
        n_eval_episodes: number of episodes to run for evaluation
        seed: base seed for reproducibility (optional)
        verbose: if True, prints progress every 10% of evaluation

    Returns:
        A dictionary with keys:
         - 'mean_return', 'std_return', 'win_rate', 'draw_rate', 'loss_rate', 'avg_ep_len', 'returns' (list)
    """
    returns = []
    wins = draws = losses = 0
    lengths = []

    for i in range(n_eval_episodes):
        # seed each episode for reproducibility (optional)
        episode_seed = None if seed is None else int(seed + i)
        obs = env.reset(seed=episode_seed)
        done = False
        G = 0.0
        ep_len = 0

        while not done:
            # deterministic greedy action from policy; if state missing, default to 'hit' (1)
            a = policy.get(obs, 1)
            obs, r, done = env.step(a)
            G += r
            ep_len += 1

        returns.append(G)
        lengths.append(ep_len)
        if G > 0:
            wins += 1
        elif G == 0:
            draws += 1
        else:
            losses += 1

        if verbose and (i + 1) % max(1, n_eval_episodes // 10) == 0:
            print(f"Eval progress: {i+1}/{n_eval_episodes}")

    returns_arr = np.array(returns, dtype=float)
    mean_ret = float(np.mean(returns_arr))
    std_ret = float(np.std(returns_arr, ddof=0))
    win_rate = wins / n_eval_episodes
    draw_rate = draws / n_eval_episodes
    loss_rate = losses / n_eval_episodes
    avg_len = float(np.mean(lengths))

    return {
        "mean_return": mean_ret,
        "std_return": std_ret,
        "win_rate": win_rate,
        "draw_rate": draw_rate,
        "loss_rate": loss_rate,
        "avg_ep_len": avg_len,
        "returns": returns,  # raw list for further analysis if desired
    }


def mc_es_blackjack(num_episodes=200_000, seed=123, verbose=False):
    """
    Monte Carlo with Exploring Starts.
    Returns:
      - Q: dict mapping (state, action) -> estimated action-value
      - policy: dict mapping state -> best action (0 or 1)
    """
    rng = np.random.RandomState(seed)

    env = BlackjackEnv(seed=seed)

    # State space limits:
    player_sums = list(range(4, 22))        # 4..21 inclusive
    dealer_showings = list(range(1, 11))    # 1..10
    usable_flags = [0,1]

    # Data structures
    returns_sum = defaultdict(float)   # sum of returns for (s,a)
    returns_count = defaultdict(float) # count for (s,a)
    Q = defaultdict(float)             # action value Q[(s,a)]
    # Initialize deterministic policy arbitrarily (e.g., always hit)
    policy = {}  # state -> action (0/1)
    for ps in player_sums:
        for ds in dealer_showings:
            for ua in usable_flags:
                s = (ps, ds, ua)
                if valid_state(ps, ua):
                    policy[s] = 1  # initial policy: hit

    # Helper to get greedy action from Q (ties broken randomly)
    def greedy_action(s):
        q0 = Q[(s,0)]
        q1 = Q[(s,1)]
        if q0 > q1:
            return 0
        elif q1 > q0:
            return 1
        else:
            # tie -> choose uniformly at random
            return int(rng.choice([0,1]))

    for ep in range(1, num_episodes+1):
        # Exploring start: pick random valid state and random first action
        # Sample a valid state uniformly:
        while True:
            player_sum = rng.randint(4, 22)  # 4..21
            dealer_show = rng.randint(1, 11) # 1..10
            usable = int(rng.choice([0,1]))
            if valid_state(player_sum, usable):
                break

        first_action = int(rng.choice([0,1]))

        # Build an env and force it to the chosen starting state.
        # We'll attempt to construct a player's hand with the desired sum and usable flag,
        # and a dealer hand whose first card equals dealer_show.
        # Try multiple times until success.
        success = False
        for attempt in range(1000):
            env.reset(seed=seed + ep + attempt)  # re-seed to vary draws
            # build player hand
            hand = build_hand_for_state(player_sum, usable, env.np_random, max_trials=2000)
            if hand is None:
                continue
            # build dealer: first card must be dealer_show; second card any
            # pick a second dealer card randomly; avoid impossible combinations: none.
            dealer_second = draw_card(env.np_random)
            env.player = hand[:]
            env.dealer = [dealer_show, dealer_second]
            obs = env._get_obs()
            # verify
            if obs == (player_sum, dealer_show, usable):
                success = True
                break
        if not success:
            # fallback: skip this episode (rare)
            continue

        # Generate an episode starting from this forced state + forced first action
        episode = []  # list of (state, action, reward) in chronological order

        # take first (forced) action
        state = env._get_obs()
        obs, reward, done = env.step(first_action)
        episode.append((state, first_action, 0.0))  # reward placed at termination; store placeholder 0 for now

        # If the step ended the episode, record final reward and finish
        if done:
            # set the final reward for the final transition
            episode[-1] = (episode[-1][0], episode[-1][1], reward)
        else:
            # continue following the current policy (deterministic greedy)
            while True:
                state = env._get_obs()
                # policy: greedy wrt current Q (ties random)
                a = policy.get(state, greedy_action(state))
                _, r, done = env.step(a)
                episode.append((state, a, r))
                if done:
                    break

        # First-visit MC updates
        # Compute returns G for each time-step. Rewards are terminal-only or along the way (we record them).
        # We will traverse episode and for each first occurrence of (s,a) update returns.
        G = 0.0
        # The episode list contains immediate rewards; but RETURNS are from that step till end.
        # We'll compute G by going backward.
        T = len(episode)
        visited_sa = set()
        # Backward accumulate
        for t in reversed(range(T)):
            s_t, a_t, r_t = episode[t]
            G = r_t + G
            sa = (s_t, a_t)
            if sa not in visited_sa:
                visited_sa.add(sa)
                returns_sum[sa] += G
                returns_count[sa] += 1.0
                Q[sa] = returns_sum[sa] / returns_count[sa]
                # Improve policy greedily at this state
                state_only = s_t
                # pick best action according to Q
                q0 = Q[(state_only, 0)]
                q1 = Q[(state_only, 1)]
                if q0 > q1:
                    policy[state_only] = 0
                elif q1 > q0:
                    policy[state_only] = 1
                else:
                    # tie: break uniformly
                    policy[state_only] = int(rng.choice([0,1]))

        # Optional diagnostics
        if verbose and (ep % (num_episodes // 1000) == 0):
            print(f"Episode {ep}/{num_episodes}")

    # Return policy and Q
    return policy, Q

def print_policy_table(policy):
    """
    Print two tables: usable ace = True and usable ace = False.
    For each table rows are player sums (descending), columns are dealer showing 1..10.
    Entry 'S' means stick (0), 'H' means hit (1), '?' unknown.
    """

    def action_char(a):
        if a == 0:
            return "S"
        elif a == 1:
            return "H"
        else:
            return "?"

    # usable ace = True: player sums typically relevant 12..21
    print("Policy when usable ace = True (rows: player sum, cols: dealer showing 1..10)")
    header = "P\\D | " + " ".join(f"{d:>2}" for d in range(1,11))
    print(header)
    print("-" * len(header))
    for ps in range(20, 11, -1):  # 20 down to 12
        row = f"{ps:>3} | "
        for d in range(1,11):
            s = (ps, d, 1)
            a = policy.get(s, None)
            row += f"{action_char(a):>2} "
        print(row)
    print("\nPolicy when usable ace = False (rows: player sum, cols: dealer showing 1..10)")
    print(header)
    print("-" * len(header))
    for ps in range(20, 3, -1):  # 20 down to 4
        row = f"{ps:>3} | "
        for d in range(1,11):
            s = (ps, d, 0)
            a = policy.get(s, None)
            row += f"{action_char(a):>2} "
        print(row)


if __name__ == "__main__":
    # Tuning: number of episodes. Increase for better accuracy.
    NUM_EPISODES = 1_000_000
    policy, Q = mc_es_blackjack(num_episodes=NUM_EPISODES, seed=123, verbose=True)
    print("\nLearned greedy policy (after MC-ES):\n")
    print_policy_table(policy)

    # Evaluate the learned policy
    # Use a fresh environment instance for evaluation (no exploring-starts needed)
    eval_env = BlackjackEnv(seed=123)   # optional seed for reproducibility
    n_eval_episodes = 20000            # tune as needed (bigger -> smaller sampling noise)
    eval_stats = evaluate_policy(policy, eval_env, n_eval_episodes=n_eval_episodes, seed=123, verbose=True)

    print("\nPolicy evaluation (deterministic greedy policy):")
    print(f"  Episodes evaluated : {n_eval_episodes}")
    print(f"  Mean return        : {eval_stats['mean_return']:.5f}")
    print(f"  Std return         : {eval_stats['std_return']:.5f}")
    print(f"  Win rate           : {eval_stats['win_rate']*100:.2f}%")
    print(f"  Draw rate          : {eval_stats['draw_rate']*100:.2f}%")
    print(f"  Loss rate          : {eval_stats['loss_rate']*100:.2f}%")
    print(f"  Avg episode length : {eval_stats['avg_ep_len']:.2f}")

    # optional quick checks of a few interesting states' Q values
    samples = [(20,5,0),(12,5,0),(12,5,1),(4,5,0)]
    print("\nSample Q-values (for inspection):")
    for s in samples:
        print(f"{s}: Q(stick)={Q.get((s,0),'NA')}, Q(hit)={Q.get((s,1),'NA')}")
