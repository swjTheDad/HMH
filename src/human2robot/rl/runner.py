"""Standard PPO runner for the full-body interaction task."""

from rsl_rl.runners import OnPolicyRunner


class InteractionOnPolicyRunner(OnPolicyRunner):
    """Standard 29-DoF PPO with trajectory-consistent episode initialization."""

    def learn(
        self,
        num_learning_iterations: int,
        init_at_random_ep_len: bool = False,
    ):
        # The command already performs randomized state initialization at a valid
        # motion frame. Randomizing the generic episode counter would truncate that
        # segment before it reaches the reference motion's final frame.
        del init_at_random_ep_len
        return super().learn(
            num_learning_iterations=num_learning_iterations,
            init_at_random_ep_len=False,
        )
