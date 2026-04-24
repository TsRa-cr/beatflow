import sys
sys.path.insert(0, r"C:\Users\tsra8\AppData\Roaming\Python\Python313\site-packages")

import os, math, random, shutil
import bpy
import librosa
import numpy as np

FPS = 30
MAX_DURATION = 60
MAX_ACCENTS = 70
FRAMES_DIR = r"D:\新软件\frames_v4"

AUDIO_PATH = sys.argv[sys.argv.index("--") + 1]

G = -9.8
BALL_R = 0.22
START_X = 0.0
START_Z = 6.2

random.seed(77)

# =========================
# reset
# =========================

bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.frame_start = 1
scene.render.fps = FPS

if os.path.exists(FRAMES_DIR):
    shutil.rmtree(FRAMES_DIR)
os.makedirs(FRAMES_DIR, exist_ok=True)

# =========================
# audio accent detection
# =========================

print("Analyzing gravity-planned accents:", AUDIO_PATH)

y, sr = librosa.load(AUDIO_PATH, sr=None, mono=True, duration=MAX_DURATION)
duration = min(librosa.get_duration(y=y, sr=sr), MAX_DURATION)
scene.frame_end = int(duration * FPS)

harmonic, percussive = librosa.effects.hpss(y)
S = np.abs(librosa.stft(harmonic, n_fft=2048, hop_length=512))
freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
voice_band = (freqs > 250) & (freqs < 4200)

onset_env = librosa.onset.onset_strength(
    S=S[voice_band],
    sr=sr,
    hop_length=512,
    aggregate=np.mean
)
onset_env = librosa.util.normalize(onset_env)

peaks = librosa.util.peak_pick(
    onset_env,
    pre_max=4,
    post_max=4,
    pre_avg=9,
    post_avg=9,
    delta=0.16,
    wait=8
)

accent_times = librosa.frames_to_time(peaks, sr=sr, hop_length=512)
accent_times = [float(t) for t in accent_times if 0.5 < t < duration - 0.8]

# 去掉太密集的点，否则真实重力没时间下落
clean = []
last = -999
for t in accent_times:
    if t - last >= 0.34:
        clean.append(t)
        last = t

accent_times = clean[:MAX_ACCENTS]

if len(accent_times) < 8:
    accent_times = [0.7 + i * 0.55 for i in range(int((duration - 1.2) / 0.55))]

print("Accent count:", len(accent_times))
print("Duration:", duration)

# =========================
# render settings
# =========================

scene.render.engine = "BLENDER_EEVEE"
scene.render.resolution_x = 1280
scene.render.resolution_y = 720
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = os.path.join(FRAMES_DIR, "frame_")

try:
    scene.eevee.use_bloom = True
    scene.eevee.bloom_intensity = 0.28
    scene.eevee.bloom_radius = 7.0
    scene.eevee.taa_render_samples = 64
except Exception:
    pass

if scene.world is None:
    scene.world = bpy.data.worlds.new("World")
scene.world.color = (0.004, 0.004, 0.012)

# =========================
# materials
# =========================

def mat(name, base, emission=None, strength=0, roughness=0.25, metallic=0.0, alpha=1.0):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    m.blend_method = "BLEND"

    bsdf = m.node_tree.nodes.get("Principled BSDF")
    if bsdf:
        if "Base Color" in bsdf.inputs:
            bsdf.inputs["Base Color"].default_value = base
        if "Alpha" in bsdf.inputs:
            bsdf.inputs["Alpha"].default_value = alpha
        if "Roughness" in bsdf.inputs:
            bsdf.inputs["Roughness"].default_value = roughness
        if "Metallic" in bsdf.inputs:
            bsdf.inputs["Metallic"].default_value = metallic
        if "Transmission Weight" in bsdf.inputs:
            bsdf.inputs["Transmission Weight"].default_value = 0.55
        if "IOR" in bsdf.inputs:
            bsdf.inputs["IOR"].default_value = 1.45
        if emission:
            if "Emission Color" in bsdf.inputs:
                bsdf.inputs["Emission Color"].default_value = emission
            if "Emission Strength" in bsdf.inputs:
                bsdf.inputs["Emission Strength"].default_value = strength
    return m

mat_floor = mat("black reflective floor", (0.006,0.006,0.012,1), (0.02,0.03,0.06,1), 0.06, 0.05, 0.3)
mat_wall = mat("dark violet wall", (0.008,0.006,0.026,1), (0.025,0.01,0.08,1), 0.16)
mat_wood = mat("real warm wood", (0.68,0.34,0.13,1), (0.45,0.18,0.05,1), 0.04, 0.32)
mat_wood_dark = mat("wood grain", (0.18,0.08,0.025,1))
mat_edge = mat("neon edge", (0.05,0.12,0.22,1), (0.05,0.45,1,1), 1.8)
mat_glass = mat("thick glass ball", (0.22,0.78,1,0.55), (0.08,0.55,1,1), 3.0, 0.02, 0, 0.65)
mat_core = mat("pink inner core", (1,0.2,0.85,1), (1,0.05,0.7,1), 5.5)
mat_flash = mat("impact flash", (0.6,0.9,1,1), (0.25,0.75,1,1), 9.0)

# =========================
# scene objects
# =========================

bpy.ops.mesh.primitive_plane_add(size=26, location=(0,0,-0.12))
floor = bpy.context.object
floor.data.materials.append(mat_floor)

bpy.ops.mesh.primitive_cube_add(size=1, location=(0,2.1,2.0))
wall = bpy.context.object
wall.scale = (10.5,0.08,8.8)
wall.data.materials.append(mat_wall)

bpy.ops.object.light_add(type="AREA", location=(0,-5,8))
key = bpy.context.object
key.data.energy = 900
key.data.size = 7

bpy.ops.object.light_add(type="POINT", location=(-4,-3,6))
pink = bpy.context.object
pink.data.color = (1,0.12,0.72)
pink.data.energy = 420

bpy.ops.object.light_add(type="POINT", location=(4,-3,6))
blue = bpy.context.object
blue.data.color = (0.12,0.55,1)
blue.data.energy = 460

# =========================
# gravity-planned path
# 每个重音点就是下一次落板时间
# 木板位置根据真实抛物线计算
# =========================

def clamp(v, a, b):
    return max(a, min(b, v))

points = []
velocities_after_hit = []

x = START_X
z = START_Z
current_time = accent_times[0]
out_vx = random.uniform(-1.2, 1.2)
out_vz = 2.2

points.append({
    "time": current_time,
    "frame": int(current_time * FPS),
    "x": x,
    "z": z,
    "in_vx": 0,
    "in_vz": -3,
    "out_vx": out_vx,
    "out_vz": out_vz,
    "angle": 0
})

for i in range(1, len(accent_times)):
    prev = points[-1]
    t0 = prev["time"]
    t1 = accent_times[i]
    dt = max(0.34, t1 - t0)

    # 下一次落点的横向位置随机，但受真实速度限制
    desired_dx = random.uniform(-1.45, 1.45)
    next_x = clamp(prev["x"] + desired_dx, -3.4, 3.4)

    # 横向速度由下一次重音时间反推
    out_vx = (next_x - prev["x"]) / dt

    # 真实重力下落：z2 = z1 + vz*dt + 0.5*g*dt^2
    # 这一步是核心：木板高度不是随便摆，是由下一次重音时间算出来
    chosen_out_vz = random.uniform(1.15, 2.65)
    next_z = prev["z"] + chosen_out_vz * dt + 0.5 * G * dt * dt

    # 防止下降太慢，看起来像横移
    if next_z > prev["z"] - 0.22:
        next_z = prev["z"] - random.uniform(0.25, 0.42)
        chosen_out_vz = (next_z - prev["z"] - 0.5 * G * dt * dt) / dt

    # 防止掉太深导致镜头难看
    if next_z < -8.0:
        break

    in_vx = out_vx
    in_vz = chosen_out_vz + G * dt

    # 计划下一段反弹速度
    next_out_vx = random.uniform(-2.2, 2.2)
    next_out_vz = random.uniform(1.2, 2.8)

    # 木板角度：根据入射速度和出射速度反推碰撞法线
    vin = np.array([in_vx, in_vz], dtype=float)
    vout = np.array([next_out_vx, next_out_vz], dtype=float)

    if np.linalg.norm(vin) < 0.001:
        vin = np.array([0, -1.0])
    if np.linalg.norm(vout) < 0.001:
        vout = np.array([0, 1.0])

    vin_n = vin / np.linalg.norm(vin)
    vout_n = vout / np.linalg.norm(vout)

    normal = vout_n - vin_n
    if np.linalg.norm(normal) < 0.01:
        normal = np.array([0, 1.0])
    normal = normal / np.linalg.norm(normal)

    tangent = np.array([normal[1], -normal[0]])

    angle = math.atan2(-tangent[1], tangent[0])
    angle = clamp(angle, -0.45, 0.45)

    points.append({
        "time": t1,
        "frame": int(t1 * FPS),
        "x": next_x,
        "z": next_z,
        "in_vx": in_vx,
        "in_vz": in_vz,
        "out_vx": next_out_vx,
        "out_vz": next_out_vz,
        "angle": angle
    })

print("Gravity collision points:", len(points))

# =========================
# create planks
# =========================

def bevel(obj, amount=0.035, segments=4):
    be = obj.modifiers.new("soft bevel", "BEVEL")
    be.width = amount
    be.segments = segments
    obj.modifiers.new("weighted normals", "WEIGHTED_NORMAL")

def plank_normal(angle):
    return math.sin(angle), math.cos(angle)

def create_plank(p):
    nx, nz = plank_normal(p["angle"])

    # 木板表面应在球心下方法线方向 BALL_R
    cx = p["x"] - nx * (BALL_R + 0.04)
    cz = p["z"] - nz * (BALL_R + 0.04)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx,0,cz))
    plank = bpy.context.object
    plank.name = "gravity timed plank"
    plank.scale = (1.55,0.16,0.075)
    plank.rotation_euler[1] = p["angle"]
    plank.data.materials.append(mat_wood)
    bevel(plank)

    for k in range(5):
        bpy.ops.mesh.primitive_cube_add(size=1, location=(cx,-0.175,cz - 0.045 + k*0.023))
        grain = bpy.context.object
        grain.scale = (1.42,0.012,0.004)
        grain.rotation_euler[1] = p["angle"] + random.uniform(-0.015,0.015)
        grain.data.materials.append(mat_wood_dark)

    bpy.ops.mesh.primitive_cube_add(size=1, location=(cx,-0.19,cz + 0.095))
    edge = bpy.context.object
    edge.scale = (1.48,0.018,0.012)
    edge.rotation_euler[1] = p["angle"]
    edge.data.materials.append(mat_edge)

for p in points:
    create_plank(p)

# =========================
# single glass ball
# =========================

bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=32, radius=BALL_R, location=(points[0]["x"],0,points[0]["z"] + 1))
ball = bpy.context.object
ball.name = "single gravity glass ball"
ball.data.materials.append(mat_glass)
bpy.ops.object.shade_smooth()

bpy.ops.mesh.primitive_uv_sphere_add(segments=32, ring_count=16, radius=BALL_R*0.42, location=ball.location)
core = bpy.context.object
core.name = "inner glowing core"
core.data.materials.append(mat_core)
bpy.ops.object.shade_smooth()

# =========================
# animate true gravity trajectory
# =========================

first = points[0]
start_frame = max(1, first["frame"] - int(FPS*0.45))
ball.location = (first["x"],0,first["z"] + 1.1)
core.location = ball.location
ball.keyframe_insert("location", frame=start_frame)
core.keyframe_insert("location", frame=start_frame)

for i in range(len(points)-1):
    p = points[i]
    n = points[i+1]

    f0 = p["frame"]
    f1 = n["frame"]
    dt_total = max(0.001, n["time"] - p["time"])

    vx = (n["x"] - p["x"]) / dt_total
    vz = (n["z"] - p["z"] - 0.5 * G * dt_total * dt_total) / dt_total

    # 碰撞瞬间压缩
    ball.location = (p["x"],0,p["z"])
    core.location = ball.location
    ball.scale = (1.14,1.14,0.76)
    core.scale = (1.04,1.04,0.9)
    ball.keyframe_insert("location", frame=f0)
    ball.keyframe_insert("scale", frame=f0)
    core.keyframe_insert("location", frame=f0)
    core.keyframe_insert("scale", frame=f0)

    ball.scale = (1,1,1)
    core.scale = (1,1,1)
    ball.keyframe_insert("scale", frame=f0+5)
    core.keyframe_insert("scale", frame=f0+5)

    # 中间采样真实抛物线，不是假中点
    samples = max(3, int((f1-f0)/5))
    for s in range(1, samples+1):
        alpha = s / samples
        frame = int(f0 + (f1-f0) * alpha)
        tt = dt_total * alpha

        x = p["x"] + vx * tt
        z = p["z"] + vz * tt + 0.5 * G * tt * tt

        ball.location = (x,0,z)
        core.location = ball.location
        ball.rotation_euler = (i*0.35 + alpha*1.8, i*0.17, i*0.27 + alpha*1.2)
        ball.keyframe_insert("location", frame=frame)
        ball.keyframe_insert("rotation_euler", frame=frame)
        core.keyframe_insert("location", frame=frame)

# 最后一个点
last = points[-1]
ball.location = (last["x"],0,last["z"])
core.location = ball.location
ball.keyframe_insert("location", frame=last["frame"])
core.keyframe_insert("location", frame=last["frame"])

# =========================
# impact effects
# =========================

for p in points:
    f = p["frame"]
    x = p["x"]
    z = p["z"]

    bpy.ops.mesh.primitive_uv_sphere_add(segments=24, ring_count=12, radius=0.09, location=(x,-0.05,z))
    flash = bpy.context.object
    flash.data.materials.append(mat_flash)
    bpy.ops.object.shade_smooth()

    flash.hide_render = True
    flash.hide_viewport = True
    flash.keyframe_insert("hide_render", frame=max(1,f-1))
    flash.keyframe_insert("hide_viewport", frame=max(1,f-1))

    flash.hide_render = False
    flash.hide_viewport = False
    flash.scale = (1.35,1.35,1.35)
    flash.keyframe_insert("hide_render", frame=f)
    flash.keyframe_insert("hide_viewport", frame=f)
    flash.keyframe_insert("scale", frame=f)

    flash.scale = (0.04,0.04,0.04)
    flash.keyframe_insert("scale", frame=f+7)

    flash.hide_render = True
    flash.hide_viewport = True
    flash.keyframe_insert("hide_render", frame=f+8)
    flash.keyframe_insert("hide_viewport", frame=f+8)

# =========================
# camera tracking
# =========================

bpy.ops.object.empty_add(type="PLAIN_AXES", location=ball.location)
target = bpy.context.object
target.name = "camera target"

for p in points:
    target.location = (p["x"],0,p["z"])
    target.keyframe_insert("location", frame=p["frame"])

bpy.ops.object.camera_add(location=(0,-6.4,START_Z+2.2))
camera = bpy.context.object
scene.camera = camera
camera.data.lens = 50
camera.data.dof.use_dof = True
camera.data.dof.focus_object = target
camera.data.dof.aperture_fstop = 3.0

con = camera.constraints.new(type="TRACK_TO")
con.target = target
con.track_axis = "TRACK_NEGATIVE_Z"
con.up_axis = "UP_Y"

for p in points:
    camera.location = (p["x"]*0.3, -6.4, p["z"]+2.25)
    camera.keyframe_insert("location", frame=p["frame"])

# =========================
# render
# =========================

print("Rendering true-gravity vocal accent frames to:", FRAMES_DIR)
bpy.ops.render.render(animation=True)
print("DONE")