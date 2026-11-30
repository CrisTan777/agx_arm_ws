import mujoco
import numpy as np

from .environment import FPS, HORIZON, expert_plan, frames_for


VIDEO_WIDTH, VIDEO_HEIGHT = 768, 352


def video_frame(env, overview, wrist, method, frame, phase):
    from PIL import Image, ImageDraw

    picture = Image.new("RGB", (VIDEO_WIDTH, VIDEO_HEIGHT), (19, 24, 30))
    picture.paste(Image.fromarray(frames_for(env, overview, "overview")), (0, 26))
    picture.paste(Image.fromarray(frames_for(env, wrist, "wrist_rgb")).resize((256, 192)), (512, 76))
    text = ImageDraw.Draw(picture)
    text.text((12, 8), "MUJOCO / PIPER X", fill="white")
    text.text((526, 56), "WRIST RGB", fill="white")
    text.text((526, 284), f"{method.upper()}  |  {frame / FPS:05.2f}s", fill="white")
    text.text((526, 305), phase.upper(), fill="#8cd4cc")
    text.text((526, 326), f"Cube height {env.data.body('block').xpos[2] * 100:.1f} cm", fill="#aab9c6")
    return np.asarray(picture)


def rollout(env, renderer, agent, method, xy, video=None):
    """执行一次抓放。闭环策略实现 reset() 和 (frame, env, renderer) -> action。"""
    env.reset(xy)
    plan = phases = None
    if method == "expert":
        plan, phases = expert_plan(env)
    elif method == "replay":
        plan = agent
    else:
        agent.reset()
    observations, actions, blocks = [], [], []
    overview = writer = None
    try:
        if video:
            import imageio_ffmpeg

            overview = mujoco.Renderer(env.model, height=326, width=512)
            writer = imageio_ffmpeg.write_frames(str(video), (VIDEO_WIDTH, VIDEO_HEIGHT), fps=FPS,
                                                codec="libx264", macro_block_size=1,
                                                output_params=["-movflags", "+faststart"])
            writer.send(None)
        for frame in range(HORIZON):
            observations.append(env.state())
            blocks.append(env.data.body("block").xpos.copy())
            action = plan[frame] if plan is not None else agent(frame, env, renderer)
            actions.append(action)
            if writer:
                label = phases[frame] if phases is not None else ("fixed commands" if method == "replay" else "closed loop")
                writer.send(video_frame(env, overview, renderer, method, frame, label))
            env.step(action)
    finally:
        if writer is not None:
            writer.close()
        if overview is not None:
            overview.close()
    if video:
        np.savez_compressed(video.with_suffix(".npz"), state=np.asarray(observations), action=np.asarray(actions),
                            block_xyz=np.asarray(blocks), time=np.arange(HORIZON) / FPS,
                            phase=np.asarray(phases) if phases is not None else np.full(HORIZON, method))
    return env.result()
