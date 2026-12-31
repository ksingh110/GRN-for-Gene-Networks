VERSION_LABEL = "v1.5"

DEFAULT_LEARNING_RATE = 0.2
DEFAULT_MIN_SHARE = 0.05


class AdaptiveMutationWeights:
    def __init__(
        self,
        move_damage,
        learning_rate=DEFAULT_LEARNING_RATE,
        min_share=DEFAULT_MIN_SHARE,
        start_weights=None,
    ):
        self.learning_rate = learning_rate
        self.min_share = min_share

        base = {
            move: 1.0 / damage
            for move, damage in move_damage.items()
        }
        if start_weights:
            base = {
                move: start_weights.get(move, weight)
                for move, weight in base.items()
            }
        self.weights = _normalize(base)
        self.initial_weights = dict(self.weights)

        self.attempts = {move: 0 for move in self.weights}
        self.improvements = {move: 0 for move in self.weights}
        self.total_reward = {move: 0.0 for move in self.weights}
        self.history = []

        self._pending = []

    def weights_for(self, moves):
        return [
            self.weights.get(move, self.min_share)
            for move in moves
        ]

    def record(self, move, parent_score, child_score):
        if move is None:
            return

        reward = _reward(parent_score, child_score)

        self.attempts[move] = self.attempts.get(move, 0) + 1
        if reward > 0:
            self.improvements[move] = (
                self.improvements.get(move, 0) + 1
            )
        self.total_reward[move] = (
            self.total_reward.get(move, 0.0) + reward
        )

        self._pending.append((move, reward))

    def update(self, generation_number=None):
        if not self._pending:
            return self.weights

        reward_sum = {move: 0.0 for move in self.weights}
        reward_count = {move: 0 for move in self.weights}

        pending = self._pending

        for move, reward in pending:
            if move not in reward_sum:
                reward_sum[move] = 0.0
                reward_count[move] = 0
            reward_sum[move] += reward
            reward_count[move] += 1

        self._pending = []

        generation_attempts = dict(reward_count)
        generation_improvements = {move: 0 for move in reward_count}
        for move, reward in pending:
            if reward > 0:
                generation_improvements[move] += 1

        mean_reward = {
            move: (reward_sum[move] / reward_count[move])
            if reward_count[move]
            else 0.0
            for move in reward_sum
        }

        total = sum(mean_reward.values())

        if total > 0:
            blended = {}

            for move, weight in self.weights.items():
                share = mean_reward.get(move, 0.0) / total
                blended[move] = (
                    (1.0 - self.learning_rate) * weight
                    + self.learning_rate * share
                )

            self.weights = _apply_floor(
                _normalize(blended),
                self.min_share,
            )

        self.history.append(
            {
                "generation": generation_number,
                "weights": {
                    move: round(weight, 6)
                    for move, weight in self.weights.items()
                },
                "attempts": generation_attempts,
                "improvements": generation_improvements,
            }
        )

        return self.weights

    def summary(self):
        return {
            "version": VERSION_LABEL,
            "learning_rate": self.learning_rate,
            "min_share": self.min_share,
            "initial_weights": {
                move: round(weight, 4)
                for move, weight in self.initial_weights.items()
            },
            "final_weights": {
                move: round(weight, 4)
                for move, weight in self.weights.items()
            },
            "attempts": dict(self.attempts),
            "improvements": dict(self.improvements),
            "mean_reward": {
                move: round(
                    self.total_reward[move] / self.attempts[move],
                    6,
                )
                if self.attempts.get(move)
                else 0.0
                for move in self.attempts
            },
            "generations": self.history,
        }

    def format_summary(self):
        lines = [
            f"Mutation weights [{VERSION_LABEL}] "
            "(start -> final, improved/attempted):"
        ]

        for move in sorted(
            self.weights,
            key=lambda m: self.weights[m],
            reverse=True,
        ):
            attempts = self.attempts.get(move, 0)
            improvements = self.improvements.get(move, 0)
            lines.append(
                f"  {move:<20s} "
                f"{self.initial_weights.get(move, 0.0):.3f} -> "
                f"{self.weights[move]:.3f}  "
                f"({improvements}/{attempts})"
            )

        return "\n".join(lines)


def build_run_summary(target_pattern, trials, refinements, carryover=False):
    def compact(entry):
        return {
            key: value
            for key, value in entry.items()
            if key != "generations"
        }

    moves = []
    for entry in trials:
        for move in entry["final_weights"]:
            if move not in moves:
                moves.append(move)

    aggregate = {
        "mean_final_weights": {
            move: round(
                sum(entry["final_weights"].get(move, 0.0) for entry in trials)
                / len(trials),
                4,
            )
            for move in moves
        }
        if trials
        else {},
        "total_attempts": {
            move: sum(entry["attempts"].get(move, 0) for entry in trials)
            for move in moves
        },
        "total_improvements": {
            move: sum(entry["improvements"].get(move, 0) for entry in trials)
            for move in moves
        },
    }

    return {
        "version": VERSION_LABEL,
        "target_pattern": target_pattern,
        "carryover": carryover,
        "trials_run": len(trials),
        "successes": sum(1 for entry in trials if entry["converged"]),
        "aggregate": aggregate,
        "trials": [compact(entry) for entry in trials],
        "refinements": [compact(entry) for entry in refinements],
    }


def _reward(parent_score, child_score):
    if parent_score is None or child_score is None:
        return 0.0

    if parent_score <= 0 or parent_score == float("inf"):
        return 0.0

    improvement = (parent_score - child_score) / parent_score

    return improvement if improvement > 0 else 0.0


def _normalize(weights):
    total = sum(weights.values())

    if total <= 0:
        equal = 1.0 / len(weights) if weights else 0.0
        return {move: equal for move in weights}

    return {
        move: weight / total
        for move, weight in weights.items()
    }


def _apply_floor(weights, min_share):
    if not weights:
        return weights

    if min_share * len(weights) >= 1.0:
        return _normalize({move: 1.0 for move in weights})

    floored = {
        move: max(weight, min_share)
        for move, weight in weights.items()
    }

    return _normalize(floored)
