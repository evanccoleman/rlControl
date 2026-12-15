# environments.py

import gymnasium as gym

from envs.pomdp_wrapper import POMDPWrapper
from envs.docking_env import make_env as make_docking_env
from envs.memory_wrappers import FrameStack, PreviousAction

# the spacecraft docking task, and how -p names its three conditions
DOCKING_ENV = "CWHDocking-v0"
DOCKING_CONDITIONS = {None: "full",
                      "remove_velocity": "position",
                      "outage": "outage",
                      "remove_velocity_and_outage": "outage",
                      }

def create_docking_env(pomdp_type: str = None,
                       prev_action: bool = None,
                       docking_options: dict = None,
                       render_mode: str = None,
                       ):
    """
    Creates the spacecraft docking task (envs/docking_env.py).

    Its conditions use the same names as the POMDPWrapper where they
    can: None -> position and velocity, "remove_velocity" -> position
    only, "outage" -> position only with measurement outages.

    docking_options are passed on to docking_env.make_env
    (outage_length, fix_change, lost_penalty, ...). Observations are
    divided by fixed units (100 m, 0.5 m/s) unless scale=False is
    among them, so that agents without a normalizer of their own
    get inputs of order one.

    render_mode "human" or "rgb_array" draws the episode
    (envs/docking_render.py); None draws nothing.
    """

    if pomdp_type not in DOCKING_CONDITIONS:
        raise ValueError(f"{DOCKING_ENV} has no condition '{pomdp_type}'. "
                         f"Use one of {list(DOCKING_CONDITIONS)}.")
    condition = DOCKING_CONDITIONS[pomdp_type]

    options = {"scale": True, "render_mode": render_mode}
    options.update(docking_options or {})
    if prev_action is not None:
        options["prev_action"] = prev_action
    env = make_docking_env(condition, **options)

    # the full-state condition has no previous-action option of its own
    if condition == "full" and prev_action:
        env = PreviousAction(env)

    return env

def create_env(env_type: str = None,
               quiet: bool = False,
               pomdp_type: str = None,
               render_mode: str = None,
               trackbodyid: int = None,
               stack_size: int = None,
               prev_action: bool = None,
               docking_options: dict = None,
               ):
    """
    Creates a Gymnasium environment.

    Can make the environment partially observable
    using the POMDPWrapper class.

    If render_mode is None, it is derived from quiet
    (quiet=True -> None, quiet=False -> "human"). Pass
    render_mode explicitly (e.g. "rgb_array") to override.

    quiet=True always suppresses a live "human" viewer even when
    render_mode was explicitly set to "human". Offscreen modes like
    "rgb_array" pass through, so video recording still works when
    both quiet and save_video are requested.

    If trackbodyid is provided, the underlying MuJoCo env is
    created with a tracking camera following that body.

    env_type "CWHDocking-v0" creates the spacecraft docking task
    (see create_docking_env). It is drawn only when render_mode is
    given: leaving -q off does not open a window for it, so that a
    training command cannot start drawing every step by accident.
    study/watch_docking.py is the way to watch it.

    stack_size > 1 wraps the environment so that the agent sees the
    last stack_size observations (envs/memory_wrappers.py). Do not
    combine it with FrameDDPG, which keeps its own stack.

    prev_action=True appends the previous action to the observation.
    The two hidden-velocity docking conditions do this by default;
    everything else does not.
    """

    # the docking task is drawn only on request (see above)
    docking_render_mode = render_mode
    if quiet and docking_render_mode == "human":
        docking_render_mode = None

    # derive render_mode from quiet if not explicitly provided
    if render_mode is None:
        render_mode = "human" if not quiet else None

    # quiet always wins over a live viewer; offscreen modes are fine
    if quiet and render_mode == "human":
        render_mode = None

    env_kwargs = {"render_mode": render_mode}

    # attach tracking camera if a body id was provided
    # (type 1 = mjCAMERA_TRACKING)
    if trackbodyid is not None:
        env_kwargs["default_camera_config"] = {
            "type": 1,
            "trackbodyid": trackbodyid,
            "distance": 4.0,
        }

    # make docking, pomdp or mdp env
    if env_type == DOCKING_ENV:
        env = create_docking_env(pomdp_type, prev_action, docking_options,
                                 render_mode=docking_render_mode)
    elif pomdp_type is not None:
        env = POMDPWrapper(env_type, pomdp_type=pomdp_type, **env_kwargs)
    else:
        env = gym.make(env_type, **env_kwargs)

    # optionally append the previous action to the observation
    if prev_action and env_type != DOCKING_ENV:
        env = PreviousAction(env)

    # optionally stack frames for agents that do not stack for themselves
    if stack_size is not None and stack_size > 1:
        env = FrameStack(env, stack_size)

    # track non-discounted returns automatically
    env = gym.wrappers.RecordEpisodeStatistics(env)

    return env
