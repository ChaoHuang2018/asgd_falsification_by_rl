from gymnasium.envs.registration import register

register(
    id="gymnasium_env/AsyncSGDEnv",
    entry_point="gymnasium_env.envs:async_sgd_env",
)
