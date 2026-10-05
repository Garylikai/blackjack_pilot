import numpy as np

import gymnasium as gym
from gymnasium import spaces

from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.env_checker import check_env

from typing import Dict, Any, List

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

    This environment corresponds to the expanded version of the blackjack problem
    described in Example 5.1 in Reinforcement Learning: An Introduction
    by Sutton and Barto [<a href="#blackjack_ref">1</a>].

    ## Action Space
    The action shape is `(1,)` in the range `{0, 1, 2, 3}` indicating
    whether to stick, hit, double, or split.

    - 0: Stick
    - 1: Hit
    - 2: Double (only allowed on first action of a hand with exactly 2 cards)
    - 3: Split (only allowed on first action of a hand with exactly 2 cards of equal value)

    ## Observation Space
    The observation consists of a 5-tuple containing: the player's current sum,
    the value of the dealer's one showing card (1-10 where 1 is ace),
    whether the player holds a usable ace (0 or 1),
    whether the player can double on this hand (0 or 1),
    and whether the player can split on this hand (0 or 1).

    The observation is returned as `(int(), int(), int(), int(), int())`.

    ## Starting State
    The starting state is initialised with the following values.

    | Observation               | Values         |
    |---------------------------|----------------|
    | Player current sum        |  4, 5, ..., 21 |
    | Dealer showing card value |  1, 2, ..., 10 |
    | Usable Ace                |  0, 1          |
    | Can Double                |  0, 1          |
    | Can Split                 |  0, 1          |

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
    * v2: Support for double and split actions
    * v1: Fix the natural handling in Blackjack
    * v0: Initial version release
    """

    def __init__(self, natural=False, sab=False, max_splits=1):
        # Actions: 0=stand, 1=hit, 2=double, 3=split
        self.action_space = spaces.Discrete(4)

        # Observation: (player_sum, dealer_upcard, usable_ace, can_double, can_split)
        self.observation_space = spaces.Tuple(
            (
                spaces.Discrete(32),  # player sum 0..31
                spaces.Discrete(11),  # dealer upcard 0..10 (we use 1..10)
                spaces.Discrete(2),  # usable ace 0/1
                spaces.Discrete(2),  # can_double 0/1
                spaces.Discrete(2),  # can_split 0/1
            )
        )

        # Flag to payout 1.5 on a "natural" blackjack win, like casino rules
        # Ref: http://www.bicyclecards.com/how-to-play/blackjack/
        self.natural = natural

        # Flag for full agreement with the (Sutton and Barto, 2018) definition. Overrides self.natural
        self.sab = sab

        # Maximum number of splits allowed (e.g. max_splits=1 => up to 2 hands)
        self.max_splits = int(max_splits)

        # List of lists (each player's hand)
        self.hands = []

        # Bet for each hand (float)
        self.bets = []

        # Whether hand is finished (True) or still active (False)
        self.hand_done = []

        # Whether this hand hasn't had any action yet (used to permit double/split only on first action)
        self.hand_first_action = []

        # Per-hand resolved rewards (accumulated)
        self.hand_rewards = []

        # Whether this hand started as a natural (only for initial un-split hand)
        self.initial_natural = []

        # Index into self.hands for active hand
        self.current_hand_idx = 0

        # self.dealer: dealer hand (list)
        self.dealer = None

        # Note: episode terminates only after all hands resolved and dealer play completed.
        # For split-created hands, natural blackjack handling follows the simple rule:
        # a 'natural' is considered only if the hand had two cards from initial deal (i.e., initial hands).

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        # Deal initial hands
        self.dealer = draw_hand(self.np_random)
        player = draw_hand(self.np_random)

        # initialize single-player-hands queue
        self.hands = [player]
        self.bets = [1.0]
        self.hand_done = [False]
        self.hand_first_action = [True]
        self.hand_rewards = [0.0]
        self.initial_natural = [is_natural(player)]
        self.current_hand_idx = 0
        return self._get_obs(), {}

    def _get_obs_from_hand(self, hand_index_hand):
        """
        Helper: compute observation from a specific hand (either list object or index).
        Accepts either an index into self.hands or a hand list directly.
        Returns tuple (player_sum, dealer_upcard_value, usable_ace)
        """
        if isinstance(hand_index_hand, int):
            hand = self.hands[hand_index_hand]
        else:
            hand = hand_index_hand

        player_sum, player_usable_ace = _hand_sum_and_usable_ace(hand)
        dealer_upcard = self.dealer[0]
        return player_sum, dealer_upcard, player_usable_ace

    def _current_can_double(self):
        """A hand can be doubled if it's the first action on that hand and it has exactly 2 cards."""
        idx = self.current_hand_idx
        if self.hand_done[idx]:
            return False
        if not bool(self.hand_first_action[idx] and len(self.hands[idx]) == 2):
            return False
        return True

    def _current_can_split(self):
        """
        A hand can be split if it's the first action, has two cards that are equal in value,
        and we haven't exceeded allowed splits.
        """
        idx = self.current_hand_idx
        if self.hand_done[idx]:
            return False
        if not (self.hand_first_action[idx] and len(self.hands[idx]) == 2):
            return False
        # card equality check (value equality)
        if self.hands[idx][0] != self.hands[idx][1]:
            return False
        # Ensure we don't exceed splits. For example, max_splits=1 => at most 2 hands.
        if len(self.hands) >= (1 + self.max_splits):
            return False
        return True

    def _get_obs(self):
        """Return observation for the currently active hand."""
        idx = self.current_hand_idx
        # If all hands finished (should be terminal), still return some obs about last hand or zeros
        if idx >= len(self.hands):
            player_sum, dealer_upcard, usable_ace = self._get_obs_from_hand(idx-1)
            return (player_sum, dealer_upcard, usable_ace, 0, 0)

        player_sum, dealer_upcard, usable_ace = self._get_obs_from_hand(idx)
        can_double = 1 if self._current_can_double() else 0
        can_split = 1 if self._current_can_split() else 0
        return (player_sum, dealer_upcard, usable_ace, can_double, can_split)

    def step(self, action):
        """
        Single environment step. Operates on the currently active hand.
        Actions:
            0 -> stand
            1 -> hit
            2 -> double
            3 -> split
        Returns: obs, reward, terminated, truncated(False), info
        Note: intermediate steps may return small immediate rewards (e.g., bust) and continue.
        Final termination occurs only when all hands are resolved and dealer play finished.
        """
        assert self.action_space.contains(action), f"Invalid action: {action}"
        idx = self.current_hand_idx

        current_hand = self.hands[idx]
        current_bet = self.bets[idx]
        reward = 0.0
        terminated = False

        # For clarity: update that we've taken the first action on this hand whenever an actionable
        # command (hit/double/stand/split) is processed.
        # Note split leaves hand_first_action for the two new hands as True.
        if action == 1:  # HIT
            # append one card
            current_hand.append(draw_card(self.np_random))
            # after the hit the hand is no longer eligible for double/split (first action consumed)
            self.hand_first_action[idx] = False
            if is_bust(current_hand):
                # immediate bust: record reward for this hand and mark done
                self.hand_done[idx] = True
                # pay negative bet for this hand
                self.hand_rewards[idx] = -current_bet
                reward = self.hand_rewards[idx]
                # move to next hand if any
                self.current_hand_idx += 1
                # If there are no more hands, resolve dealer (which has no effect on already-busted hands)
                if self.current_hand_idx >= len(self.hands):
                    # resolve remaining hands (if any), play dealer and finish episode
                    dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                    reward += dealer_reward  # include any leftover rewards (often zero if all busted)
                    terminated = True
            else:
                # non-bust hit: no immediate reward, continue on same hand
                reward = 0.0
                terminated = False

        elif action == 0:  # STAND
            # stand on this hand -> mark done and move to next
            self.hand_first_action[idx] = False
            self.hand_done[idx] = True
            # If this was last hand, resolve dealer and compute rewards for unfinished hands
            self.current_hand_idx += 1
            if self.current_hand_idx >= len(self.hands):
                dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                reward += dealer_reward
                terminated = True
            else:
                # continue to next hand; no immediate reward
                reward = 0.0
                terminated = False

        elif action == 2:  # DOUBLE
            if not self._current_can_double():
                # illegal action — treat as no-op with zero reward (could alternatively raise or penalize)
                # For training, it's better to return a deterministic response (no-op) rather than crash.
                # But also we set hand_first_action to False to reflect attempt
                reward = -current_bet
                self.hand_first_action[idx] = False
                self.hand_done[idx] = True
                self.current_hand_idx += 1
                if self.current_hand_idx >= len(self.hands):
                    dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                    reward += dealer_reward
                    terminated = True
                else:
                    terminated = False
            else:
                # Double the bet, draw exactly one card, and finish this hand immediately
                self.bets[idx] = current_bet * 2.0
                current_bet = self.bets[idx]
                current_hand.append(draw_card(self.np_random))
                self.hand_first_action[idx] = False
                if is_bust(current_hand):
                    # immediate bust after double: lose doubled bet
                    self.hand_done[idx] = True
                    self.hand_rewards[idx] = -current_bet
                    reward = self.hand_rewards[idx]
                    self.current_hand_idx += 1
                    if self.current_hand_idx >= len(self.hands):
                        dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                        reward += dealer_reward
                        terminated = True
                else:
                    # not busted -> mark finished; proceed similarly to a stand
                    self.hand_done[idx] = True
                    self.current_hand_idx += 1
                    if self.current_hand_idx >= len(self.hands):
                        dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                        reward = dealer_reward
                        terminated = True
                    else:
                        reward = 0.0
                        terminated = False

        elif action == 3:  # SPLIT
            if not self._current_can_split():
                # illegal split; treat as no-op (or you may penalize). We choose no-op and mark as not first action.
                reward = -current_bet
                self.hand_first_action[idx] = False
                self.hand_done[idx] = True
                self.current_hand_idx += 1

                if self.current_hand_idx >= len(self.hands):
                    dealer_reward = self._resolve_dealer_and_compute_remaining_rewards()
                    reward += dealer_reward
                    terminated = True
                else:
                    terminated = False
            else:
                # Perform split: replace current hand by two hands:
                # original pair value v; create hand A = [v, draw], hand B = [v, draw]
                v0 = self.hands[idx][0]
                v1 = self.hands[idx][1]
                # create two new hands
                first_new = [v0, draw_card(self.np_random)]
                second_new = [v1, draw_card(self.np_random)]
                # replace current hand with first_new, insert second_new just after it
                self.hands[idx] = first_new
                self.hands.insert(idx + 1, second_new)
                # Update bets and bookkeeping: duplicate the bet
                bet = self.bets[idx]
                self.bets[idx] = bet
                self.bets.insert(idx + 1, bet)
                # Update done/first_action/rewards/initial_natural for the new hands
                self.hand_done[idx] = False
                self.hand_done.insert(idx + 1, False)
                self.hand_first_action[idx] = True
                self.hand_first_action.insert(idx + 1, True)
                self.hand_rewards[idx] = 0.0
                self.hand_rewards.insert(idx + 1, 0.0)
                # initial_natural for split hands should be False (they came from split), so we set False
                self.initial_natural[idx] = False
                self.initial_natural.insert(idx + 1, False)
                # Do not change current_hand_idx (we will play the first split hand next)
                reward = 0.0
                terminated = False

        return self._get_obs(), float(reward), bool(terminated), False, {}

    def _resolve_dealer_and_compute_remaining_rewards(self):
        """
        Play out dealer's hand (draw until sum_hand >= 17). Compute rewards for all hands
        that are not already resolved (i.e., not busted earlier), add to self.hand_rewards,
        and return the sum of all outstanding rewards (excluding those already given).
        Note: self.hand_rewards already contains negative rewards for hands that busted earlier.
        """
        # play dealer (if not present)
        if self.dealer is None:
            self.dealer = draw_hand(self.np_random)
        # dealer draws until 17 or more (soft 17 stands in this implementation)
        while sum_hand(self.dealer) < 17:
            self.dealer.append(draw_card(self.np_random))
        
        dealer_score = score(self.dealer)
        total_new_rewards = 0.0

        # For any hand not marked as done with assigned reward (i.e., not busted earlier),
        # compute reward now and mark done.
        for i, _ in enumerate(self.hands):
            if self.hand_done[i] and self.hand_rewards[i] != 0.0:
                # already resolved (e.g., busted earlier), skip
                continue
            if self.hand_done[i] and self.hand_rewards[i] == 0.0:
                # stand-without-resolution, compare hand to dealer and apply natural / sab rules if appropriate
                raw_cmp = cmp(score(self.hands[i]), dealer_score)
                r = raw_cmp * self.bets[i]

                # natural handling: apply only if this hand originally was an untouched two-card natural
                if self.sab and self.initial_natural[i] and not is_natural(self.dealer):
                    # S&B conventions: player natural wins (reward = +1 * bet)
                    r = 1.0 * self.bets[i]
                elif (not self.sab and self.natural and self.initial_natural[i] and raw_cmp == 1.0):
                    # legacy: win with natural is worth 1.5 * bet (only if player beat dealer)
                    r = 1.5 * self.bets[i]

                self.hand_rewards[i] = r

            # ensure hand marked done
            self.hand_done[i] = True
            total_new_rewards += self.hand_rewards[i]

        return total_new_rewards


class BlackjackObsWrapper(gym.ObservationWrapper):
    """
    Convert tuple observation (player_sum, dealer_upcard, usable_ace, can_double, can_split)
    into a single float32 numpy array suitable for neural network input.
    Also normalize sensible features.
    """
    def __init__(self, env):
        super().__init__(env)
        # New observation space is Box with 5 floats
        # We'll normalize player_sum by 32, dealer_upcard by 10, others are 0/1.
        low = np.array([0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        high = np.array([1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)

    def observation(self, obs):
        # obs: tuple(...) as defined
        player_sum, dealer_upcard, usable_ace, can_double, can_split = obs
        # normalize
        v = np.array([
            float(player_sum) / 32.0,        # in [0,1]
            float(dealer_upcard) / 10.0,     # in [0,1]
            float(usable_ace),               # 0/1
            float(can_double),               # 0/1
            float(can_split)                 # 0/1
        ], dtype=np.float32)
        return v

# PPO training & policy inspection
def make_vec_env(n_envs=1):
    """
    Create a DummyVecEnv containing BlackjackEnv wrapped by BlackjackObsWrapper.
    """
    def _init():
        env = BlackjackEnv(natural=False, sab=False, max_splits=1)
        env = BlackjackObsWrapper(env)
        return env
    if n_envs == 1:
        return DummyVecEnv([_init])
    else:
        return DummyVecEnv([_init for _ in range(n_envs)])


def evaluate_policy(
    model,
    env,
    n_eval_episodes: int = 5000,
    seed: int | None = None,
    deterministic: bool = True,
    verbose: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate a trained policy (e.g. PPO) deterministically (or stochastically if deterministic=False)
    on a single Gymnasium environment for `n_eval_episodes` episodes.

    Args:
        model: a trained RL model with `predict(obs, deterministic=...)` (e.g. stable-baselines3 PPO)
        env: a single (non-vectorized) Gymnasium environment instance
        n_eval_episodes: number of episodes to run for evaluation
        seed: optional base seed; if provided each episode is seeded with seed + i
        deterministic: whether to use deterministic actions from the model
        verbose: prints progress every 10% if True

    Returns:
        A dictionary with keys:
          - 'mean_return', 'std_return' : float
          - 'win_rate', 'draw_rate', 'loss_rate' : float
          - 'avg_ep_len' : float
          - 'returns' : List[float] (raw episodic returns)
          - 'lengths' : List[int] (raw episode lengths)
    """
    returns: List[float] = []
    lengths: List[int] = []
    wins = draws = losses = 0

    # Confirm env is not a vectorized environment (VecEnv)
    # If it is, prefer passing env.envs[0] or wrap it to a single env for evaluation.
    if hasattr(env, "envs"):
        raise ValueError(
            "Vectorized environment detected. Please pass a single (non-vectorized) env instance "
            "for evaluation, e.g. env.envs[0]."
        )

    for i in range(n_eval_episodes):
        # deterministic episode-level seeding (optional)
        if seed is not None:
            obs, _ = env.reset(seed=int(seed) + i)
        else:
            obs, _ = env.reset()

        done = False
        ep_reward = 0.0
        ep_len = 0

        # If the model is recurrent, model.predict may return/expect states/masks.
        # We rely on the simple common signature: action, _ = model.predict(obs, deterministic=...)
        while not done:
            # Model.predict should accept the raw obs returned by env.reset()/env.step().
            # Many implementations expect a single observation, not a batch.
            try:
                action, _ = model.predict(obs, deterministic=deterministic)
            except TypeError:
                # fallback if model.predict has a different signature
                action = model.predict(obs)
            # Normalize action to scalar or correct dtype expected by env.step()
            # action may be numpy array, tensor, list, or scalar
            if isinstance(action, (list, tuple)):
                a = int(np.array(action).squeeze())
            else:
                # numpy/tensor/scalar
                a = int(np.array(action).squeeze())

            # Gymnasium step returns (obs, reward, terminated, truncated, info)
            step_out = env.step(a)
            if len(step_out) == 5:
                obs, reward, terminated, truncated, _ = step_out
                done = bool(terminated or truncated)
            else:
                # Backwards-compatibility: older gym may return (obs, reward, done, info)
                obs, reward, done, _ = step_out

            ep_reward += float(reward)
            ep_len += 1

        returns.append(ep_reward)
        lengths.append(ep_len)
        if ep_reward > 0:
            wins += 1
        elif ep_reward == 0:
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
        "returns": returns,
        "lengths": lengths,
    }


def print_policy_tables(model):
    """
    Query trained PPO `model` to produce ASCII tables:
      1) HARD totals (no usable ace)
      2) SOFT totals (usable ace)
      3) PAIRS (splitting)
    Observations are formed to match BlackjackObsWrapper normalization.
    """
    act_map = {0: "S", 1: "H", 2: "D", 3: "P"}  # S=Stand, H=Hit, D=Double, P=Split
    dealer_cards = [1] + list(range(2, 11))
    header = "      " + "  ".join([" A" if d == 1 else f"{d:>2}" for d in dealer_cards])

    def query_action(p_sum, d_card, usable_ace, can_double, can_split):
        obs = np.array([
            float(p_sum) / 32.0,
            float(d_card) / 10.0,
            float(usable_ace),
            float(can_double),
            float(can_split)
        ], dtype=np.float32)
        action, _ = model.predict(obs, deterministic=True)
        return act_map.get(int(action), str(int(action)))

    print("\n" + "="*50)
    print("                PPO POLICY TABLES")
    print("="*50)

    # Soft totals (usable ace)
    print("\n--- SOFT TOTALS (Usable ace) ---")
    print("(Assume first turn: double allowed)")
    print(header)
    for p_sum in range(20, 11, -1):  # soft 20 down to soft 12
        row = f"{p_sum:>2} |"
        for d in dealer_cards:
            a = query_action(p_sum, d, usable_ace=1, can_double=1, can_split=0)
            row += f"   {a}"
        print(row)

    # Hard totals (no usable ace)
    print("\n--- HARD TOTALS (No usable ace) ---")
    print("(Assume first turn: double allowed)")
    print(header)
    for p_sum in range(20, 3, -1):   # 20 down to 4
        row = f"{p_sum:>2} |"
        for d in dealer_cards:
            a = query_action(p_sum, d, usable_ace=0, can_double=1, can_split=0)
            row += f"   {a}"
        print(row)

    # Pairs (splitting)
    print("\n--- PAIRS (Splitting) ---")
    print("(Assume first turn: double allowed, split allowed)")
    print(header)
    pairs = [
        ("A-A", 12, 1),
        ("T-T", 20, 0),
        ("9-9", 18, 0),
        ("8-8", 16, 0),
        ("7-7", 14, 0),
        ("6-6", 12, 0),
        ("5-5", 10, 0),
        ("4-4", 8,  0),
        ("3-3", 6,  0),
        ("2-2", 4,  0),
    ]
    for label, p_sum, u_ace in pairs:
        row = f"{label:>3}|"
        for d in dealer_cards:
            a = query_action(p_sum, d, usable_ace=u_ace, can_double=1, can_split=1)
            row += f"   {a}"
        print(row)


if __name__ == "__main__":
    # Build vectorized env (used for training)
    venv = make_vec_env(n_envs=1)

    # Also create a single wrapped env for evaluation and table queries
    eval_env = make_vec_env(n_envs=1).envs[0]

    # Policy network architecture (pi / vf heads)
    policy_kwargs = dict(net_arch=[dict(pi=[128, 128], vf=[128, 128])])

    # Create PPO model
    model = PPO(
        "MlpPolicy",
        venv,
        verbose=1,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        ent_coef=0.01,
        policy_kwargs=policy_kwargs,
        tensorboard_log="./ppo_blackjack_tb/"
    )

    # Optional evaluation callback: uses eval_env (non-vector) internally
    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="./logs/best_model",
        log_path="./logs/results",
        eval_freq=5000,
        n_eval_episodes=1000,
        deterministic=True
    )

    # Train
    total_timesteps = 1_000_000
    model.learn(total_timesteps=total_timesteps, callback=eval_callback)

    # Save model
    model.save("ppo_blackjack_model")

    # Evaluate deterministically
    eval_stats = evaluate_policy(model, eval_env, n_eval_episodes=20000, seed=2025, deterministic=True, verbose=True)

    print("Evaluation results:")
    print(f" Mean return : {eval_stats['mean_return']:.5f} ± {eval_stats['std_return']:.5f}")
    print(f" Win rate    : {eval_stats['win_rate']*100:.2f}%")
    print(f" Draw rate   : {eval_stats['draw_rate']*100:.2f}%")
    print(f" Loss rate   : {eval_stats['loss_rate']*100:.2f}%")
    print(f" Avg ep len  : {eval_stats['avg_ep_len']:.2f}")

    # Print policy tables
    print_policy_tables(model)
