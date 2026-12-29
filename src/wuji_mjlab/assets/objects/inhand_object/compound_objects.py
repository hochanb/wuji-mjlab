# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Wuji Technology Co., Ltd.
"""In-hand objects assembled from primitive geoms.

Each object is one free body named ``cube`` whose origin (the pivot) is the total
centre of mass, so the reorient task terms that look up ``cube`` /
``cube_visual`` / ``cube_center`` work unchanged. The first part keeps the
``cube`` / ``cube_visual`` geom names; other parts are ``cube_<i>`` /
``cube_<i>_visual``. Contact parameters match ``xmls/cube.xml``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import mujoco
import numpy as np

if TYPE_CHECKING:
  from mjlab.entity import EntityCfg

_IDENTITY = (1.0, 0.0, 0.0, 0.0)
_CYL_ALONG_Y = (float(np.cos(np.pi / 4)), float(-np.sin(np.pi / 4)), 0.0, 0.0)

# Same density as the 54 mm / 120 g reorient cube.
CUBE_DENSITY = 0.120 / 0.054**3


@dataclass(frozen=True)
class Part:
  """A primitive in the object frame before COM centring.

  ``size`` follows MuJoCo: box half extents, cylinder (radius, half length)
  along the geom z axis.
  """

  kind: str  # "box" | "cylinder"
  size: tuple[float, ...]
  pos: tuple[float, float, float]
  rgba: tuple[float, float, float, float]
  quat: tuple[float, float, float, float] = _IDENTITY
  density: float = CUBE_DENSITY

  @property
  def volume(self) -> float:
    if self.kind == "box":
      return 8.0 * float(np.prod(self.size))
    return float(np.pi * self.size[0] ** 2 * 2.0 * self.size[1])


def _quat_mul(a, b) -> np.ndarray:
  w1, x1, y1, z1 = a
  w2, x2, y2, z2 = b
  return np.array(
    [
      w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
      w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
      w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
      w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ]
  )


def _rotate_vec(quat, v) -> np.ndarray:
  conj = (quat[0], -quat[1], -quat[2], -quat[3])
  return _quat_mul(_quat_mul(quat, (0.0, *v)), conj)[1:]


def _parts_com(parts: list[Part]) -> np.ndarray:
  masses = np.array([p.density * p.volume for p in parts])
  return (masses[:, None] * np.array([p.pos for p in parts])).sum(0) / masses.sum()


def _rotate_about(parts: list[Part], pivot: np.ndarray, quat) -> list[Part]:
  """Rigidly rotate parts (position and orientation) about a pivot point."""
  conj = (quat[0], -quat[1], -quat[2], -quat[3])
  out = []
  for p in parts:
    rel = _quat_mul(_quat_mul(quat, (0.0, *(np.asarray(p.pos) - pivot))), conj)[1:]
    out.append(
      Part(
        kind=p.kind,
        size=p.size,
        pos=tuple((pivot + rel).tolist()),
        rgba=p.rgba,
        quat=tuple(_quat_mul(quat, p.quat).tolist()),
        density=p.density,
      )
    )
  return out


# The stapler lid opening [deg] (front of the upper assembly lifted about the hinge).
STAPLER_OPEN_DEG = 7.5


def stapler_parts(open_deg: float = STAPLER_OPEN_DEG) -> list[Part]:
  """Stapler: base plate, y-axis hinge cylinder, and an upper assembly (outer
  U frame around an inner staple magazine) opened by ``open_deg`` about the
  hinge. Long axis is x; the hinge is at the -x end."""
  black = (0.1, 0.1, 0.1, 1.0)
  gray = (0.5, 0.5, 0.52, 1.0)
  red = (0.8, 0.12, 0.12, 1.0)
  silver = (0.78, 0.8, 0.82, 1.0)

  base_hx, base_hy, base_hz = 0.065, 0.0175, 0.004  # 13.0 x 3.5 x 0.8 cm
  hinge_r, hinge_hl = 0.0085, 0.015
  hinge = np.array([-base_hx + hinge_r, 0.0, base_hz + hinge_r])
  lift = 0.005  # upper assembly raised so the protruding magazine clears the base
  x0, x1 = float(hinge[0]), 0.06  # upper assembly spans hinge -> front
  cx, hx = (x0 + x1) / 2, (x1 - x0) / 2

  # Closed-pose z levels (before lift): walls 0.004..0.020, top plate 0.020..0.024.
  wall_y, wall_hy = 0.01325, 0.00175
  inner_hy = wall_y - wall_hy  # frame inner half width
  gap = 0.001  # magazine side clearance to the frame inner faces
  mag_bottom, mag_top = 0.004 - 0.005, 0.020  # protrudes 5 mm below the frame
  upper = [
    Part("box", (hx, 0.015, 0.002), (cx, 0.0, 0.022 + lift), red),
    Part("box", (hx, wall_hy, 0.008), (cx, wall_y, 0.012 + lift), red),
    Part("box", (hx, wall_hy, 0.008), (cx, -wall_y, 0.012 + lift), red),
    Part(
      "box",
      (0.055, inner_hy - gap, (mag_top - mag_bottom) / 2),
      (0.002, 0.0, (mag_top + mag_bottom) / 2 + lift),
      silver,
    ),
  ]
  # The +x end lifts: rotate about the hinge's y axis by -open_deg.
  half = np.radians(-open_deg) / 2
  open_quat = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)
  return [
    Part("box", (base_hx, base_hy, base_hz), (0.0, 0.0, 0.0), black),
    Part("cylinder", (hinge_r, hinge_hl), tuple(hinge.tolist()), gray, _CYL_ALONG_Y),
    *_rotate_about(upper, hinge, open_quat),
  ]


def stapler_fingertip_targets(
  open_deg: float = STAPLER_OPEN_DEG,
) -> tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...]:
  """Fingertip (point, outward direction) targets in the stapler body frame.

  Thumb first: on the top plate, 1 cm in from its front (+x, away from the
  hinge) edge. Index to pinky: along the underside of the base plate, front to
  back. See ``InHandReorientCommandCfg.fingertip_targets``.
  """
  parts = stapler_parts(open_deg)
  com = _parts_com(parts)
  base, top = parts[0], parts[2]

  def on(part: Part, local, normal):
    point = np.asarray(part.pos) + _rotate_vec(part.quat, local) - com
    direction = _rotate_vec(part.quat, normal)
    return tuple(point.round(5).tolist()), tuple(direction.round(5).tolist())

  thumb = on(top, (top.size[0] - 0.01, 0.0, top.size[2]), (0.0, 0.0, 1.0))
  fingers = [
    on(base, (x, 0.0, -base.size[2]), (0.0, 0.0, -1.0))
    for x in (0.045, 0.015, -0.015, -0.045)
  ]
  return (thumb, *fingers)


def cube_parts() -> list[Part]:
  """The 54 mm / 120 g reorient cube as a single box."""
  return [Part("box", (0.027, 0.027, 0.027), (0.0, 0.0, 0.0), (0.85, 0.55, 0.2, 1.0))]


def spray_parts(
  radius: float = 0.0203125,
  height: float = 0.1171875,
  trigger_radius: float = 0.01,
  trigger_height: float = 0.01875,
) -> list[Part]:
  """Spray can: a cylindrical body along z (40.6 mm across, 117.2 mm tall)
  and a cylindrical trigger (button) centred on its top (20 mm across,
  18.75 mm tall); the reorient cube's density (~121 g)."""
  body = Part("cylinder", (radius, height / 2), (0.0, 0.0, 0.0), (0.2, 0.45, 0.85, 1.0))
  trigger = Part(
    "cylinder",
    (trigger_radius, trigger_height / 2),
    (0.0, 0.0, height / 2 + trigger_height / 2),
    (0.85, 0.15, 0.12, 1.0),
  )
  return [body, trigger]


def remocon_parts(
  length: float = 0.16 * 2 / 3,
  width: float = 0.045,
  thickness: float = 0.018,
  key: float = 0.009,
  pitch: float = 0.012,
  key_height: float = 0.003,
  grid_x: float = -0.015,
  power_inset: float = 0.02,
  power_key: float = 0.014,
  scale: float = 1.25,
) -> list[Part]:
  """Remote control: a slab (10.7 x 4.5 x 1.8 cm before ``scale``; 13.3 x
  5.6 x 2.25 cm at 1.25; long axis x, top end +x, buttons +z) with a 3 x 4
  grid of square keys (9 mm, 3 mm proud, 12 mm pitch before ``scale``; 3
  across, 4 along the length) centred across the width at ``grid_x`` and a
  power key (``power_key`` across, 14 mm before ``scale``) ``power_inset`` below
  the top end. ``scale`` multiplies every
  length. Box primitives only, so collisions use the exact boxes (no convex
  hull)."""
  body_color = (0.12, 0.12, 0.14, 1.0)
  key_color = (0.75, 0.76, 0.78, 1.0)
  length, width, thickness = length * scale, width * scale, thickness * scale
  key, pitch, key_height = key * scale, pitch * scale, key_height * scale
  grid_x, power_inset, power_key = (
    grid_x * scale,
    power_inset * scale,
    power_key * scale,
  )
  hx, hy, hz = length / 2, width / 2, thickness / 2
  kh, kz = key / 2, key_height / 2
  z = hz + kz
  keys = [
    Part(
      "box",
      (kh, kh, kz),
      (grid_x + (1.5 - row) * pitch, (1 - col) * pitch, z),
      key_color,
    )
    for row in range(4)  # top row first
    for col in range(3)  # left (+y, seen facing the buttons with the top up) first
  ]
  ph = power_key / 2
  power = Part("box", (ph, ph, kz), (hx - power_inset, 0.0, z), (0.8, 0.12, 0.1, 1.0))
  return [Part("box", (hx, hy, hz), (0.0, 0.0, 0.0), body_color), *keys, power]


_CYL_ALONG_X = (float(np.cos(np.pi / 4)), 0.0, float(np.sin(np.pi / 4)), 0.0)

# Flashlight (long axis x, head at +x): body tube, a slightly thicker head and a
# rocker switch on the body's +z side, a little towards the head: a bezel on
# the body and a rocker on it, tilted FLASHLIGHT_ROCKER_DEG front end up (off);
# pressing the front end rocks it over to the other side (on, ARTICULATIONS).
FLASHLIGHT_SCALE = 1.2 * 1.25  # on the 2.6 cm x 11 cm body below
FLASHLIGHT_BODY_RADIUS = 0.013 * FLASHLIGHT_SCALE  # 3.9 cm diameter
# The body's front end (where the head attaches) is fixed; its tail quarter is
# cut off: 16.5 cm -> 12.4 cm.
FLASHLIGHT_BODY_FRONT_X = 0.055 * FLASHLIGHT_SCALE
FLASHLIGHT_BODY_HALF_LENGTH = 0.055 * FLASHLIGHT_SCALE * 0.75  # 12.4 cm long
FLASHLIGHT_HEAD_RADIUS = 0.016 * FLASHLIGHT_SCALE  # 4.8 cm diameter
FLASHLIGHT_HEAD_HALF_LENGTH = (
  0.015 * FLASHLIGHT_SCALE * 0.75
)  # 3.4 cm long (3/4 length)
FLASHLIGHT_SWITCH_SCALE = 1.5  # on the switch at FLASHLIGHT_SCALE
FLASHLIGHT_SWITCH_HALF = tuple(
  h * FLASHLIGHT_SCALE * FLASHLIGHT_SWITCH_SCALE for h in (0.006, 0.004)
) + (0.0025,)  # rocker 2.7 x 1.8 x 0.5 cm
FLASHLIGHT_BEZEL_HALF = (
  FLASHLIGHT_SWITCH_HALF[0] + 0.001,
  FLASHLIGHT_SWITCH_HALF[1] + 0.001,
  0.0015,
)  # 2.9 x 2.0 x 0.3 cm
FLASHLIGHT_ROCKER_DEG = 10.0  # each way from flat
FLASHLIGHT_SWITCH_X = (
  0.015 * FLASHLIGHT_SCALE
)  # switch centre (x = 0: uncut body middle)


def flashlight_rocker_pivot() -> np.ndarray:
  """The rocker's pivot (parts frame): the bezel's top centre."""
  return np.array(
    [FLASHLIGHT_SWITCH_X, 0.0, FLASHLIGHT_BODY_RADIUS + 2 * FLASHLIGHT_BEZEL_HALF[2]]
  )


def flashlight_parts() -> list[Part]:
  """Flashlight: body cylinder, thicker head cylinder at +x, rocker switch
  (bezel, rocker) on +z."""
  body_r, body_hl = FLASHLIGHT_BODY_RADIUS, FLASHLIGHT_BODY_HALF_LENGTH
  sz = FLASHLIGHT_SWITCH_HALF[2]
  pivot = flashlight_rocker_pivot()
  rocker = Part(
    "box",
    FLASHLIGHT_SWITCH_HALF,
    tuple((pivot + (0, 0, sz)).tolist()),
    (0.9, 0.35, 0.05, 1.0),
  )
  half = np.radians(-FLASHLIGHT_ROCKER_DEG) / 2  # front (+x) end up
  tilt = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)
  return [
    Part(
      "cylinder",
      (body_r, body_hl),
      (FLASHLIGHT_BODY_FRONT_X - body_hl, 0.0, 0.0),
      (0.15, 0.15, 0.17, 1.0),
      _CYL_ALONG_X,
    ),
    Part(
      "cylinder",
      (FLASHLIGHT_HEAD_RADIUS, FLASHLIGHT_HEAD_HALF_LENGTH),
      (FLASHLIGHT_BODY_FRONT_X + FLASHLIGHT_HEAD_HALF_LENGTH, 0.0, 0.0),
      (0.75, 0.76, 0.78, 1.0),
      _CYL_ALONG_X,
    ),
    Part(
      "box",
      FLASHLIGHT_BEZEL_HALF,
      (FLASHLIGHT_SWITCH_X, 0.0, body_r + FLASHLIGHT_BEZEL_HALF[2]),
      (0.1, 0.1, 0.1, 1.0),
    ),
    *_rotate_about([rocker], pivot, tilt),
  ]


def iphone18pro_parts(
  length: float = 0.150,
  width: float = 0.0719,
  thickness: float = 0.00875,
  mass: float = 0.211,
) -> list[Part]:
  """Phone sized as an iPhone 18 Pro (15.0 x 7.19 x 0.875 cm, 211 g;
  long axis x, top end +x, screen +z) with a 3 x 4 grid of thin square keys
  (1.5 mm tall) on the front, 90% of the width wide and as far from the
  bottom (-x) edge as from the long sides, two thin volume buttons on the
  upper left side and a power button just above the middle of the right side
  (left / right as seen facing the screen with the top up: +y / -y). One
  uniform density giving ``mass`` in total. Every part is a box primitive, so
  collisions use the exact boxes rather than a mesh's convex hull."""
  body_color = (0.15, 0.15, 0.17, 1.0)
  button_color = (0.75, 0.76, 0.78, 1.0)

  body_hx, body_hy, body_hz = length / 2, width / 2, thickness / 2
  # Key / pitch proportions of 8 mm keys at 10.5 mm (rows, along x) and 11 mm
  # (columns, along y) pitch, scaled so the grid spans 90% of the width.
  grid_w = 0.9 * 2 * body_hy
  unit = grid_w / (2 * 11 + 8)
  key_h, key_hz = 4 * unit, 0.00075
  pitch_x, pitch_y = 10.5 * unit, 11 * unit
  margin = body_hy - grid_w / 2
  grid_cx = -body_hx + margin + 1.5 * pitch_x + key_h
  z = body_hz + key_hz
  keys = [
    (
      "box",
      (key_h, key_h, key_hz),
      (grid_cx + (row - 1.5) * pitch_x, (col - 1) * pitch_y, z),
    )
    for row in range(4)
    for col in range(3)
  ]
  side_hy, side_hz = 0.0005, 0.0015  # 1 mm proud of the side, 3 mm tall
  y = body_hy + side_hy
  side = [  # at fractions of the half length above the middle
    ("box", (0.006, side_hy, side_hz), (0.6 * body_hx, y, 0.0)),  # volume up
    ("box", (0.006, side_hy, side_hz), (0.3867 * body_hx, y, 0.0)),  # volume down
    ("box", (0.008, side_hy, side_hz), (0.2 * body_hx, -y, 0.0)),  # power
  ]
  body = ("box", (body_hx, body_hy, body_hz), (0.0, 0.0, 0.0))
  shapes = [body, *keys, *side]
  volume = sum(8.0 * float(np.prod(size)) for _, size, _ in shapes)
  density = mass / volume
  colors = [body_color] + [button_color] * (len(shapes) - 1)
  return [
    Part(kind, size, pos, rgba, density=density)
    for (kind, size, pos), rgba in zip(shapes, colors, strict=True)
  ]


def iphone18pro_key(parts: list[Part], row: int, col: int) -> Part:
  """Front key at ``row`` / ``col`` (1-based) counted from the top left as seen
  facing the screen with the top (+x) up. ``iphone18pro_parts`` lists the keys
  row-major from the bottom (-x) row, each row from the right (-y)."""
  return parts[1 + (4 - row) * 3 + (3 - col)]


# Cutter knife (long axis x, blade end +x, flat faces +-z, slider on the +z
# face): a 15 x 2.8 x 1.5 cm handle, an 18 mm snap-off blade (1 mm thick for
# contacts, 9 cm long) inside it with its tip at the handle's front end, and a
# slider tab on the face carrying the blade (CUTTER_TRAVEL out of the front,
# ARTICULATIONS).
CUTTER_HALF = (0.075, 0.014, 0.0075)
CUTTER_BLADE_HALF = (0.045, 0.009, 0.0005)
CUTTER_SLIDER_HALF = (0.012, 0.006, 0.0025)
CUTTER_SLIDER_X = -0.03  # slider centre with the blade retracted
CUTTER_TRAVEL = 0.05
STEEL_DENSITY = 7850.0


def cutter_parts() -> list[Part]:
  """Cutter knife: handle, blade (retracted) and slider tab."""
  hx, _, hz = CUTTER_HALF
  bx = CUTTER_BLADE_HALF[0]
  sz = CUTTER_SLIDER_HALF[2]
  return [
    Part("box", CUTTER_HALF, (0.0, 0.0, 0.0), (0.95, 0.72, 0.08, 1.0)),
    Part(
      "box",
      CUTTER_BLADE_HALF,
      (hx - bx, 0.0, 0.0),
      (0.8, 0.82, 0.85, 1.0),
      density=STEEL_DENSITY,
    ),
    Part(
      "box",
      CUTTER_SLIDER_HALF,
      (CUTTER_SLIDER_X, 0.0, hz + sz),
      (0.2, 0.2, 0.22, 1.0),
    ),
  ]


# Tongs (long axis x, hinge at the -x end about y, arms in +-z): two
# 20 x 1.5 x 0.4 cm aluminium arms joined at a hinge block, with 6 mm silicone
# pads facing each other at the tips that meet when the tongs are squeezed
# shut (the arms then parallel, 1.2 cm apart). The upper arm is sprung open
# by TONG_OPEN_DEG (ARTICULATIONS).
TONG_OPEN_DEG = 15.0
TONG_ARM_HALF = (0.1, 0.0075, 0.002)
TONG_PAD_HALF = (0.012, 0.0075, 0.003)
TONG_HINGE_R = 0.008
ALUMINIUM_DENSITY = 2700.0
SILICONE_DENSITY = 1100.0


def tong_parts(open_deg: float = TONG_OPEN_DEG) -> list[Part]:
  """Tongs: lower arm, hinge cylinder and lower tip pad on the base; upper
  arm and its tip pad opened by ``open_deg`` about the hinge (tips apart)."""
  steel = (0.78, 0.8, 0.82, 1.0)
  gray = (0.45, 0.45, 0.47, 1.0)
  pad_rgba = (0.12, 0.12, 0.12, 1.0)
  ax, _, az = TONG_ARM_HALF
  px, _, pz = TONG_PAD_HALF
  gap = 4 * pz  # between the arms' inner faces when shut: the two pads
  upper_z = 2 * az + gap  # upper arm centre (lower arm centre at 0)
  hinge = np.array([-ax + TONG_HINGE_R, 0.0, upper_z / 2])
  tip_x = ax - px
  upper = [
    Part("box", TONG_ARM_HALF, (0.0, 0.0, upper_z), steel, density=ALUMINIUM_DENSITY),
    Part(
      "box",
      TONG_PAD_HALF,
      (tip_x, 0.0, upper_z - az - pz),
      pad_rgba,
      density=SILICONE_DENSITY,
    ),
  ]
  half = np.radians(-open_deg) / 2  # the tips part: about the hinge's y axis
  open_quat = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)
  return [
    Part("box", TONG_ARM_HALF, (0.0, 0.0, 0.0), steel, density=ALUMINIUM_DENSITY),
    Part(
      "cylinder",
      (TONG_HINGE_R, TONG_ARM_HALF[1] + 0.0015),
      tuple(hinge.tolist()),
      gray,
      _CYL_ALONG_Y,
      density=ALUMINIUM_DENSITY,
    ),
    Part(
      "box", TONG_PAD_HALF, (tip_x, 0.0, az + pz), pad_rgba, density=SILICONE_DENSITY
    ),
    *_rotate_about(upper, hinge, open_quat),
  ]


# Syringe (long axis x, the nozzle (needle hub) end +x, the flange across z):
# a 1.6 cm x 8 cm barrel with a finger flange at its back and a needle hub at
# its front, and a plunger (rod and thumb rest) standing 4 cm out of the back;
# the plunger on a sprung slide into the barrel (towards +x), SYRINGE_TRAVEL
# up to 5 mm short of the flange (ARTICULATIONS). Plastic throughout (solid
# barrel: ~21 g).
SYRINGE_BARREL = (0.008, 0.04)  # radius, half length
SYRINGE_FLANGE_HALF = (0.0015, 0.006, 0.018)
SYRINGE_ROD = (0.0035, 0.035)
SYRINGE_THUMB_REST = (0.009, 0.0015)
SYRINGE_TRAVEL = 0.035
PLASTIC_DENSITY = 1000.0


def syringe_parts() -> list[Part]:
  """Syringe: barrel, flange and hub (the body), plunger rod and thumb rest
  (on the slide), plunger out."""
  clear = (0.82, 0.88, 0.94, 1.0)
  white = (0.95, 0.95, 0.95, 1.0)
  blue = (0.35, 0.55, 0.9, 1.0)
  br, bh = SYRINGE_BARREL
  fx = SYRINGE_FLANGE_HALF[0]
  rod_r, rod_h = SYRINGE_ROD
  tr, th = SYRINGE_THUMB_REST
  rest = bh + 2 * fx + 0.04  # the thumb rest's inner face, 4 cm behind the flange
  d, along_x = PLASTIC_DENSITY, _CYL_ALONG_X
  return [
    Part("cylinder", (br, bh), (0.0, 0.0, 0.0), clear, along_x, d),
    Part("box", SYRINGE_FLANGE_HALF, (-bh - fx, 0.0, 0.0), clear, density=d),
    Part("cylinder", (0.003, 0.006), (bh + 0.006, 0.0, 0.0), white, along_x, d),
    Part("cylinder", (rod_r, rod_h), (-rest + rod_h, 0.0, 0.0), blue, along_x, d),
    Part("cylinder", (tr, th), (-rest - th, 0.0, 0.0), blue, along_x, d),
  ]


COMPOUND_OBJECTS = {
  "stapler": stapler_parts,
  "cube": cube_parts,
  "spray": spray_parts,
  "remocon": remocon_parts,
  "flashlight": flashlight_parts,
  "iphone18pro": iphone18pro_parts,
  # The spray with its trigger on a spring-damper slide joint (ARTICULATIONS);
  # rigid everywhere else (grasp synthesis, shapes).
  "spray_pd": spray_parts,
  # The stapler with its upper assembly on a spring hinge (ARTICULATIONS).
  "stapler_pd": stapler_parts,
  # Every key on a spring slide; the push switch on a spring slide.
  "remocon_pd": remocon_parts,
  "flashlight_pd": flashlight_parts,
  "cutter": cutter_parts,
  # The blade and slider on a friction slide (stays where it is pushed).
  "cutter_pd": cutter_parts,
  "tong": tong_parts,
  # The upper arm on a spring hinge, sprung open (ARTICULATIONS).
  "tong_pd": tong_parts,
  "syringe": syringe_parts,
  # The plunger on a sprung slide into the barrel (ARTICULATIONS).
  "syringe_pd": syringe_parts,
}


@dataclass(frozen=True)
class PartJoint:
  """Parts ``parts`` (indices into the compound's parts) on a child body,
  moving relative to the rest on one joint. The joint is passive: a spring
  (``stiffness`` [N/m or N m/rad], towards ``springref``) and a damper
  (``damping``), i.e. a PD hold at ``springref`` within ``range``."""

  name: str
  parts: tuple[int, ...]
  kind: str = "slide"  # "slide" | "hinge"
  axis: tuple[float, float, float] = (0.0, 0.0, 1.0)
  range: tuple[float, float] = (-0.004, 0.0)
  stiffness: float = 500.0
  damping: float = 2.0
  springref: float = 0.0
  # Dry friction [N or N m]: a part with no spring stays where it is pushed.
  frictionloss: float = 0.0
  # Added inertia [kg or kg m^2] and stiff limits: a light part on the default
  # limit parameters sinks millimetres past its stops at the training
  # timestep (0.01 s); with these it stays within ~0.3 mm up to 10 N.
  armature: float = 0.05
  solimp_limit: tuple[float, ...] = (0.99, 0.999, 0.0005, 0.5, 2.0)
  # Joint anchor (parts frame; a hinge turns about it), and which end of
  # ``range`` is the released pose ("upper" / "lower"; pressing moves to the
  # other end).
  anchor: tuple[float, float, float] = (0.0, 0.0, 0.0)
  rest_end: str = "upper"
  # The finger that presses it (0 thumb ... 4 pinky): the press reward waits
  # for this fingertip on its target (grasp stage).
  press_finger: int = 1

  @property
  def rest(self) -> float:
    return self.range[1] if self.rest_end == "upper" else self.range[0]

  @property
  def pressed(self) -> float:
    return self.range[0] if self.rest_end == "upper" else self.range[1]


def _stapler_hinge(open_deg: float) -> PartJoint:
  """The stapler's upper assembly (parts 2-5) on its hinge (y axis through
  the hinge cylinder): released at the modelled opening, pressed closed by
  ``open_deg`` (positive about y moves the front down) until the magazine
  meets the base. The spring is preloaded against the open stop (springref
  5 deg further open): ~0.5 N at the front at rest, ~3-5 N closed."""
  hinge = np.asarray(stapler_parts(open_deg)[1].pos, float)
  return PartJoint(
    name="lid",
    parts=(2, 3, 4, 5),
    kind="hinge",
    axis=(0.0, 1.0, 0.0),
    range=(0.0, float(np.radians(open_deg))),
    stiffness=0.5,
    damping=0.01,
    springref=float(-np.radians(5.0)),
    armature=0.001,
    anchor=tuple(hinge.tolist()),
    rest_end="lower",
    press_finger=0,  # the thumb on the top plate
  )


def _tong_hinge(open_deg: float) -> PartJoint:
  """The tongs' upper arm and pad (parts 3, 4) on the hinge (y axis through
  the hinge cylinder): released open by ``open_deg``, squeezed shut (positive
  about y moves the tip down) until the pads meet. The spring is preloaded
  against the open stop (springref 5 deg further open): ~0.8 N at the arm's
  middle at rest, ~3 N shut. The pads (parent and child bodies) do not
  collide; the stop is the shut pose."""
  hinge = np.asarray(tong_parts(open_deg)[1].pos, float)
  return PartJoint(
    name="arm",
    parts=(3, 4),
    kind="hinge",
    axis=(0.0, 1.0, 0.0),
    range=(0.0, float(np.radians(open_deg))),
    stiffness=0.8,
    damping=0.01,
    springref=float(-np.radians(5.0)),
    armature=0.001,
    anchor=tuple(hinge.tolist()),
    rest_end="lower",
    press_finger=0,  # the thumb on the upper arm
  )


# Remote control keys (the 12 grid keys and the power key): 2 mm of travel
# (of their 3.75 mm above the case), spring preloaded against the top stop
# (springref 1 mm above it: ~0.5 N at rest, ~1.5 N at the bottom).
REMOCON_KEY_TRAVEL = 0.002


def _remocon_keys() -> tuple[PartJoint, ...]:
  names = [f"key_r{row}c{col}" for row in range(4) for col in range(3)] + ["power"]
  return tuple(
    PartJoint(
      name=name,
      parts=(i + 1,),
      kind="slide",
      axis=(0.0, 0.0, 1.0),
      range=(-REMOCON_KEY_TRAVEL, 0.0),
      stiffness=500.0,
      damping=2.0,
      springref=0.001,
      press_finger=0,  # the thumb
    )
    for i, name in enumerate(names)
  )


# Flashlight rocker: a hinge across the body (y) at the bezel's top centre,
# from front end up (off) to front end down (on), 2 x FLASHLIGHT_ROCKER_DEG.
# No spring; dry friction holds either side (0.02 N m: ~1.5 N at an end).

# Spray trigger: 12 mm of travel down the can's axis (of its 18.75 mm); the
# spring is preloaded against the top stop (springref 2 mm above it: ~1 N at
# rest, ~7 N at the bottom), damped at 2 N s/m.
ARTICULATIONS: dict[str, tuple[PartJoint, ...]] = {
  "stapler_pd": (_stapler_hinge(STAPLER_OPEN_DEG),),
  "tong_pd": (_tong_hinge(TONG_OPEN_DEG),),
  "spray_pd": (
    PartJoint(
      name="trigger",
      parts=(1,),
      kind="slide",
      axis=(0.0, 0.0, 1.0),
      range=(-0.012, 0.0),
      stiffness=500.0,
      damping=2.0,
      springref=0.002,
    ),
  ),
  # Syringe plunger: SYRINGE_TRAVEL into the barrel; the spring preloaded
  # against the top stop (springref 5 mm above it: ~0.5 N at rest, ~4 N
  # pushed all the way), damped at 2 N s/m. The thumb pushes it, index and
  # middle against the flange.
  "syringe_pd": (
    PartJoint(
      name="plunger",
      parts=(3, 4),
      kind="slide",
      axis=(-1.0, 0.0, 0.0),  # pushed in: towards the nozzle (+x)
      range=(-SYRINGE_TRAVEL, 0.0),
      stiffness=100.0,
      damping=2.0,
      springref=0.005,
      press_finger=0,
    ),
  ),
  "remocon_pd": _remocon_keys(),
  "flashlight_pd": (
    PartJoint(
      name="switch",
      parts=(3,),
      kind="hinge",
      axis=(0.0, 1.0, 0.0),
      range=(0.0, float(np.radians(2 * FLASHLIGHT_ROCKER_DEG))),
      stiffness=0.0,
      damping=0.002,
      frictionloss=0.02,
      armature=0.0005,
      anchor=tuple(flashlight_rocker_pivot().tolist()),
      rest_end="lower",
      press_finger=0,  # the thumb
    ),
  ),
  # Cutter: the slider pushes the blade CUTTER_TRAVEL out of the front; no
  # spring, dry friction holds it (1 N against ~0.13 N of blade weight).
  # Heavier damping would soften the end stops (implicit damping).
  "cutter_pd": (
    PartJoint(
      name="slider",
      parts=(1, 2),
      kind="slide",
      axis=(1.0, 0.0, 0.0),
      range=(0.0, CUTTER_TRAVEL),
      stiffness=0.0,
      damping=2.0,
      frictionloss=1.0,
      rest_end="lower",
      press_finger=0,  # the thumb on the slider
    ),
  ),
}


def _part_distance(part: Part, point: np.ndarray) -> float:
  """Distance [m] from a point (parts frame) to a part's surface (negative
  inside)."""
  q = np.asarray(part.quat, float)
  conj = (q[0], -q[1], -q[2], -q[3])
  local = _rotate_vec(conj, np.asarray(point, float) - np.asarray(part.pos, float))
  if part.kind == "box":
    d = np.abs(local) - np.asarray(part.size[:3], float)
  else:
    radius, half = part.size[:2]
    d = np.array([np.hypot(local[0], local[1]) - radius, abs(local[2]) - half])
  return float(np.linalg.norm(np.maximum(d, 0.0)) + min(d.max(), 0.0))


def articulated_body(name: str, point) -> str:
  """The compound body (``cube`` or ``cube_<joint>``) carrying the part
  nearest to ``point`` (the env body frame, at the parts' COM, as grasp sets
  store tip targets): a fingertip target there moves with it."""
  parts = COMPOUND_OBJECTS[name]()
  in_parts = np.asarray(point, float) + _parts_com(parts)
  nearest = int(np.argmin([_part_distance(p, in_parts) for p in parts]))
  for joint in ARTICULATIONS.get(name, ()):
    if nearest in joint.parts:
      return f"cube_{joint.name}"
  return "cube"


# -- category instances (ArtManip-style procedural variation) ---------------


@dataclass(frozen=True)
class Variant:
  """An instance of a compound's category: the whole object scaled along
  its x, y, z axes (sizes and positions, in the released pose: a hinged
  part is scaled shut, then opened), and its joint's limit scaled
  (``joint_scale``: the hinge's opening angle or the slide's travel)."""

  scale: tuple[float, float, float] = (1.0, 1.0, 1.0)
  joint_scale: float = 1.0


# Per category: the scale range of each axis, axes drawn together (``tie``:
# a cylinder's cross-section stays round), the joint limit's scale range and
# the articulation's physics (scales of the nominal stiffness, damping and
# dry friction; emdp.randomize_physics).
VARIANT_RANGES: dict[str, dict] = {
  "stapler_pd": {
    "scale": ((0.8, 1.2), (0.75, 1.25), (0.75, 1.4)),
    "tie": (),
    "joint": (0.67, 1.6),  # opening 5 .. 12 deg
    "physics": {"joint_stiffness": (0.6, 1.6), "joint_damping": (0.5, 2.0)},
  },
  "tong_pd": {
    "scale": ((0.8, 1.15), (0.75, 1.3), (0.75, 1.5)),
    "tie": (),
    "joint": (0.67, 1.67),  # opening 10 .. 25 deg
    "physics": {"joint_stiffness": (0.6, 1.6), "joint_damping": (0.5, 2.0)},
  },
  "cutter_pd": {
    "scale": ((0.8, 1.2), (0.75, 1.25), (0.75, 1.3)),
    "tie": (),
    "joint": (0.8, 1.2),  # travel 4 .. 6 cm (at x scale 1)
    "physics": {"joint_damping": (0.5, 2.0), "joint_frictionloss": (0.5, 2.0)},
  },
  "syringe_pd": {
    "scale": ((0.8, 1.25), (0.75, 1.3), (0.75, 1.3)),
    "tie": ((1, 2),),  # the barrel's round cross-section (y, z)
    "joint": (0.7, 1.0),  # travel 2.5 .. 3.5 cm (at x scale 1)
    "physics": {"joint_stiffness": (0.6, 1.6), "joint_damping": (0.5, 2.0)},
  },
  "spray_pd": {
    "scale": ((0.8, 1.2), (0.8, 1.2), (0.8, 1.2)),
    "tie": ((0, 1),),  # the can's round cross-section (x, y)
    "joint": (0.7, 1.2),  # trigger travel 8 .. 14 mm (at z scale 1)
    "physics": {"joint_stiffness": (0.6, 1.6), "joint_damping": (0.5, 2.0)},
  },
}


def sample_variant(name: str, rng: np.random.Generator) -> Variant:
  r = VARIANT_RANGES[name]
  s = [float(rng.uniform(*lim)) for lim in r["scale"]]
  for group in r["tie"]:
    for k in group[1:]:
      s[k] = s[group[0]]
  return Variant(scale=tuple(s), joint_scale=float(rng.uniform(*r["joint"])))


def _rot(quat) -> np.ndarray:
  m = np.zeros(9)
  mujoco.mju_quat2Mat(m, np.asarray(quat, float))
  return m.reshape(3, 3)


def _scale_parts(parts: list[Part], s) -> list[Part]:
  """Parts scaled along the frame's axes (axis-aligned parts: a cylinder's
  radius by the mean of its two cross axes' scales)."""
  s = np.asarray(s, float)
  out = []
  for p in parts:
    g = np.abs(_rot(p.quat)).T @ s  # the part's own axes' scales
    if p.kind == "box":
      size = tuple((np.asarray(p.size) * g).tolist())
    else:
      size = (p.size[0] * float(np.sqrt(g[0] * g[1])), p.size[1] * float(g[2]))
    out.append(
      Part(
        p.kind, size, tuple((np.asarray(p.pos) * s).tolist()), p.rgba, p.quat, p.density
      )
    )
  return out


_HINGED = {"stapler_pd": stapler_parts, "tong_pd": tong_parts}


def variant_parts(name: str, v: Variant) -> list[Part]:
  if name in _HINGED:
    # Scaled shut, then opened about the (scaled) hinge by the variant's angle.
    joint = ARTICULATIONS[name][0]
    nominal_deg = float(np.degrees(joint.range[1]))
    parts = _scale_parts(_HINGED[name](0.0), v.scale)
    hinge = np.asarray(parts[1].pos, float)
    half = np.radians(-nominal_deg * v.joint_scale) / 2
    quat = (float(np.cos(half)), 0.0, float(np.sin(half)), 0.0)
    moved = set(joint.parts)
    opened = _rotate_about([parts[k] for k in sorted(moved)], hinge, quat)
    lookup = dict(zip(sorted(moved), opened, strict=True))
    return [lookup.get(k, part) for k, part in enumerate(parts)]
  return _scale_parts(COMPOUND_OBJECTS[name](), v.scale)


def variant_articulations(name: str, v: Variant) -> tuple[PartJoint, ...]:
  s = np.asarray(v.scale, float)
  out = []
  for j in ARTICULATIONS.get(name, ()):
    if j.kind == "hinge":
      hinge = np.asarray(variant_parts(name, v)[1].pos, float)
      lo, hi = j.range
      out.append(
        replace(
          j,
          anchor=tuple(hinge.tolist()),
          range=(lo * v.joint_scale, hi * v.joint_scale),
        )
      )
    else:
      along = float(np.abs(np.asarray(j.axis, float)) @ s)  # the slide axis' scale
      k = along * v.joint_scale
      out.append(
        replace(
          j,
          anchor=tuple((np.asarray(j.anchor, float) * s).tolist()),
          range=(j.range[0] * k, j.range[1] * k),
          springref=j.springref * along,
        )
      )
  return tuple(out)


def compound_spec(name: str, variant: Variant | None = None) -> mujoco.MjSpec:
  """The compound as an MjSpec (``variant``: an instance of its category,
  variant_parts / variant_articulations; None the nominal object)."""
  if variant is None:
    parts, joints = COMPOUND_OBJECTS[name](), ARTICULATIONS.get(name, ())
  else:
    parts, joints = variant_parts(name, variant), variant_articulations(name, variant)
  masses = np.array([p.density * p.volume for p in parts])
  com = _parts_com(parts)

  spec = mujoco.MjSpec()
  spec.compiler.degree = False  # hinge ranges / springrefs are in radians
  root = spec.worldbody.add_body(name="cube")
  root.add_freejoint(name="cube_freejoint")
  # Articulated parts go on child bodies (same frame as the root, so every
  # part keeps its place) moving on their joint.
  owner = {}
  for joint in joints:
    child = root.add_body(name=f"cube_{joint.name}")
    kind = (
      mujoco.mjtJoint.mjJNT_SLIDE
      if joint.kind == "slide"
      else mujoco.mjtJoint.mjJNT_HINGE
    )
    child.add_joint(
      name=f"cube_{joint.name}_joint",
      type=kind,
      pos=(np.asarray(joint.anchor, float) - com).tolist(),
      axis=list(joint.axis),
      range=list(joint.range),
      limited=mujoco.mjtLimited.mjLIMITED_TRUE,
      stiffness=joint.stiffness,
      springref=joint.springref,
      damping=joint.damping,
      frictionloss=joint.frictionloss,
      armature=joint.armature,
      solimp_limit=list(joint.solimp_limit),
    )
    for k in joint.parts:
      owner[k] = child
  for i, (part, mass) in enumerate(zip(parts, masses, strict=True)):
    body = owner.get(i, root)
    if part.kind == "box":
      geom_type, size = mujoco.mjtGeom.mjGEOM_BOX, list(part.size)
    else:
      geom_type, size = mujoco.mjtGeom.mjGEOM_CYLINDER, [*part.size, 0.0]
    common = dict(
      type=geom_type,
      size=size,
      pos=(np.asarray(part.pos) - com).tolist(),
      quat=list(part.quat),
    )
    suffix = "" if i == 0 else f"_{i}"
    body.add_geom(
      name=f"cube{suffix}_visual",
      contype=0,
      conaffinity=0,
      density=0,
      group=2,
      rgba=list(part.rgba),
      **common,
    )
    body.add_geom(
      name=f"cube{suffix}",
      mass=float(mass),
      group=3,
      friction=[0.3, 0.005, 0.0001],
      conaffinity=2,
      condim=3,
      solref=[0.015, 1.0],
      solimp=[0.85, 0.85, 0.001, 0.5, 2.0],
      **common,
    )
  root.add_site(name="cube_center", pos=[0.0, 0.0, 0.0], group=4)
  return spec


def get_compound_object_cfg(name: str) -> EntityCfg:
  from functools import partial

  from mjlab.entity import EntityCfg

  return EntityCfg(spec_fn=partial(compound_spec, name))


# Part boxes: per compound, the slots of its big pieces, each a (name, parts)
# group of parts on one body (indices into the compound's parts). Slots mean
# the same across a category: 0 the body, 1 the moving part, 2 a second body
# piece (the syringe's flange). Small pieces (hinge pins, the cutter's blade
# inside the handle) are left out.
PART_BOXES: dict[str, tuple[tuple[str, tuple[int, ...]], ...]] = {
  "stapler_pd": (("base_plate", (0,)), ("lid", (2, 3, 4, 5))),
  "tong_pd": (("lower_arm", (0, 2)), ("upper_arm", (3, 4))),
  "cutter_pd": (("handle", (0,)), ("slider", (2,))),
  "syringe_pd": (("barrel", (0, 2)), ("plunger", (3, 4)), ("flange", (1,))),
  "spray_pd": (("can", (0,)), ("trigger", (1,))),
}


@dataclass(frozen=True)
class PartBox:
  """A slot's box in its body's frame (the compound spec's ``cube`` or
  ``cube_<joint>``, all joints at 0): centre, axes (columns, the body's x, y,
  z order) and half extents along them."""

  name: str
  body: str
  center: tuple[float, float, float]
  axes: tuple[tuple[float, float, float], ...]
  half: tuple[float, float, float]


def part_boxes(name: str, variant: Variant | None = None) -> list[PartBox]:
  """The compound's slot boxes (PART_BOXES): the tightest box around each
  slot's parts in the frame of its largest part, the axes reordered to the
  body's nearest (a box stays tight on the stapler's lid opened about its
  hinge)."""
  model = compound_spec(name, variant).compile()
  signs = np.array(np.meshgrid([-1, 1], [-1, 1], [-1, 1])).reshape(3, -1).T

  def rot(q) -> np.ndarray:
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, np.asarray(q, float))
    return m.reshape(3, 3)

  boxes = []
  for slot, parts in PART_BOXES[name]:
    geoms = [
      mujoco.mj_name2id(
        model, mujoco.mjtObj.mjOBJ_GEOM, "cube" if k == 0 else f"cube_{k}"
      )
      for k in parts
    ]
    bodies = {int(model.geom_bodyid[g]) for g in geoms}
    if len(bodies) != 1:
      raise ValueError(f"part box {name}/{slot}: parts on several bodies")
    largest = max(geoms, key=lambda g: float(np.prod(model.geom_aabb[g, 3:])))
    frame = rot(model.geom_quat[largest])
    order = np.argmax(np.abs(frame), axis=1)
    frame = frame[:, order] * np.sign(frame[np.arange(3), order])
    pts = np.concatenate(
      [
        model.geom_pos[g]
        + (model.geom_aabb[g, :3] + signs * model.geom_aabb[g, 3:])
        @ rot(model.geom_quat[g]).T
        for g in geoms
      ]
    )
    local = pts @ frame
    lo, hi = local.min(0), local.max(0)
    body = model.body(bodies.pop()).name
    boxes.append(
      PartBox(
        name=slot,
        body=body,
        center=tuple(((lo + hi) / 2 @ frame.T).tolist()),
        axes=tuple(map(tuple, frame.tolist())),
        half=tuple(((hi - lo) / 2).tolist()),
      )
    )
  return boxes
