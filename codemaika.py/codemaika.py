import numpy as np
import pyvista as pv
from pyvistaqt import BackgroundPlotter
from PyQt5.QtWidgets import QSlider, QLabel, QWidget, QVBoxLayout, QHBoxLayout, QPushButton, QComboBox
from PyQt5.QtCore import Qt, QTimer

# ── Constantes physiques ───────────────────────────────────────────────────────
EPS0 = 8.854e-12
G    = 9.81

# ── Paramètres des deux designs ───────────────────────────────────────────────
DESIGNS = {
    "Modèle initiale": dict(N=60, d0=1e-6, L=400e-6, t=4e-6, k=0.1,  m=1e-9),
    "Modèle modifié": dict(N=60, d0=2.45e-6, L=400e-6, t=4e-6, k=2, m=1e-9),
}

# ── Physique ──────────────────────────────────────────────────────────────────
def compute_physics(a_g: float, p: dict) -> dict:
    a    = a_g * G
    x    = (p["m"] * a) / p["k"]
    A    = p["L"] * p["t"]
    xS   = np.clip(x, -0.99 * p["d0"], 0.99 * p["d0"])
    C1   = p["N"] * EPS0 * A / (p["d0"] - xS)
    C2   = p["N"] * EPS0 * A / (p["d0"] + xS)
    C0   = p["N"] * EPS0 * A /  p["d0"]
    dC   = C1 - C2
    Q    = C0 * 3.0
    dV   = Q / C1 - 3.0
    aMax = p["k"] * p["d0"] / p["m"]
    return dict(x=x, xSafe=xS, C1=C1, C2=C2, dC=dC, deltaV=dV,
                aMax=aMax, contact=abs(x) >= p["d0"])


# ── Géométrie ─────────────────────────────────────────────────────────────────
N_ROTOR   = 8
FINGER_L  = 7e-3      # longueur d'un doigt  (m → mm visuel)
FINGER_H  = 1.4e-3
FINGER_W  = 0.4e-3
PITCH     = 1.6e-3    # pas centre-à-centre
GAP       = PITCH - FINGER_W

MASS_W    = 4.5e-3
MASS_H    = 1.7e-3
TOTAL_Z   = (2 * N_ROTOR - 1) * PITCH
MASS_D    = TOTAL_Z + 3e-3
FCENTER_X = MASS_W / 2 + FINGER_L / 2

def make_box(center, dims):
    """Retourne un maillage cube centré."""
    cx, cy, cz = center
    dx, dy, dz = dims
    return pv.Box(bounds=(cx-dx/2, cx+dx/2,
                          cy-dy/2, cy+dy/2,
                          cz-dz/2, cz+dz/2))

def build_scene_meshes():
    """
    Construit tous les maillages statiques et retourne un dict de listes.
    Les maillages rotor + masse seront déplacés à chaque frame.
    """
    meshes = {
        "substrate": [],
        "mass":      [],   # proof-mass — 1 élément
        "rotor":     [],   # doigts mobiles
        "stator":    [],   # doigts fixes
        "anchor":    [],   # cadres fixes
        "spring":    [],   # ressorts (lignes)
    }

    # Substrat
    meshes["substrate"].append(
        make_box((0, -2.7e-3, 0), (42e-3, 0.4e-3, 30e-3))
    )

    # Masse d'épreuve
    meshes["mass"].append(
        make_box((0, 0, 0), (MASS_W, MASS_H, MASS_D))
    )

    # Doigts rotor (mobiles)
    for side in (-1, 1):
        for i in range(N_ROTOR):
            z = (i - (N_ROTOR - 1) / 2) * 2 * PITCH
            meshes["rotor"].append(
                make_box((side * FCENTER_X, 0, z),
                         (FINGER_L, FINGER_H, FINGER_W))
            )

    # Doigts stator (fixes)
    n_stator = N_ROTOR - 1
    for side in (-1, 1):
        for i in range(n_stator):
            zs = -(N_ROTOR - 1) * PITCH + PITCH + i * 2 * PITCH
            meshes["stator"].append(
                make_box((side * FCENTER_X, 0, zs),
                         (FINGER_L, FINGER_H, FINGER_W))
            )

    # Cadres d'ancrage
    for side in (-1, 1):
        meshes["anchor"].append(
            make_box((side * (MASS_W/2 + FINGER_L + 1.5e-3), -0.2e-3, 0),
                     (2e-3, 2.2e-3, MASS_D + 2e-3))
        )
    for sz in (-1, 1):
        meshes["anchor"].append(
            make_box((0, -0.2e-3, sz * (MASS_D/2 + 5e-3)),
                     (4e-3, 1.8e-3, 1.5e-3))
        )

    # Ressorts (PolyData lignes)
    steps = 12
    for sz in (-1, 1):
        for sx in (-1, 1):
            z0 = sz * (MASS_D / 2)
            z1 = sz * (MASS_D / 2 + 4.5e-3)
            pts = []
            for j in range(steps + 1):
                t  = j / steps
                zz = z0 + (z1 - z0) * t
                xx = sx * 1.2e-3 + (0.3e-3 if j % 2 == 0 else -0.3e-3) * (1 if 0 < j < steps else 0)
                pts.append([xx, 0, zz])
            pts = np.array(pts)
            lines = np.hstack([[2, i, i+1] for i in range(steps)])
            spr = pv.PolyData()
            spr.points = pts
            spr.lines  = lines
            meshes["spring"].append(spr)

    return meshes


# ── Couleurs ──────────────────────────────────────────────────────────────────
COLOR = {
    "substrate": "#161b2e",
    "mass":      "#3b82f6",
    "mass_warn": "#ef4444",
    "rotor":     "#60a5fa",
    "stator":    "#ef4444",
    "anchor":    "#4b5563",
    "spring":    "#9ca3af",
    "bg":        "#0b0f1a",
}


# ── Application principale ────────────────────────────────────────────────────
class MEMSApp:
    def __init__(self):
        self.design  = "Modèle initiale"
        self.accel   = 0.0
        self.anim    = False
        self.anim_t  = 0.0

        # Plotter PyVista
        self.plotter = BackgroundPlotter(title="MEMS 3D — Peignes interdigités")
        self.plotter.set_background(COLOR["bg"])
        self.plotter.camera_position = "iso"

        # Construire la géométrie
        self.meshes = build_scene_meshes()
        self._actors = {}
        self._add_all_actors()

        # Panneau de contrôle Qt
        self._build_controls()

        # Timer animation
        self.timer = QTimer()
        self.timer.timeout.connect(self._anim_step)

    # ── Actors ────────────────────────────────────────────────────────────────
    def _add_all_actors(self):
        p = self.plotter

        for m in self.meshes["substrate"]:
            p.add_mesh(m, color=COLOR["substrate"], show_edges=False)

        self._actors["mass"] = [
            p.add_mesh(m, color=COLOR["mass"], opacity=0.88, show_edges=True,
                       edge_color="#93c5fd", line_width=1)
            for m in self.meshes["mass"]
        ]
        self._actors["rotor"] = [
            p.add_mesh(m, color=COLOR["rotor"]) for m in self.meshes["rotor"]
        ]
        for m in self.meshes["stator"]:
            p.add_mesh(m, color=COLOR["stator"])
        for m in self.meshes["anchor"]:
            p.add_mesh(m, color=COLOR["anchor"])
        for m in self.meshes["spring"]:
            p.add_mesh(m, color=COLOR["spring"], line_width=2, render_lines_as_tubes=True)

        self._spring_meshes = self.meshes["spring"]

    # ── Mise à jour physique ──────────────────────────────────────────────────
    def update(self):
        p_dict = DESIGNS[self.design]
        ph     = compute_physics(self.accel, p_dict)

        visual_scale = (GAP / 2) / p_dict["d0"]
        dz           = ph["xSafe"] * visual_scale

        # Déplacer la masse
        for m in self.meshes["mass"]:
            m.points[:, 2] = self._mass_pts_base[:, 2] + dz

        # Déplacer les doigts rotor
        for i, m in enumerate(self.meshes["rotor"]):
            m.points[:, 2] = self._rotor_pts_base[i][:, 2] + dz

        # Couleur masse (contact → rouge)
        color = COLOR["mass_warn"] if ph["contact"] else COLOR["mass"]
        for actor in self._actors["mass"]:
            actor.GetProperty().SetColor(
                *[int(color[i:i+2], 16)/255 for i in (1, 3, 5)]
            )

        # Mettre à jour le label
        info = (
            f"Design : {self.design}   a = {self.accel:.1f} g\n"
            f"x = {ph['x']*1e6:.3f} μm"
            + ("  ⚠ CONTACT" if ph["contact"] else "") + "\n"
            f"C₁ = {ph['C1']*1e15:.2f} fF   C₂ = {ph['C2']*1e15:.2f} fF\n"
            f"ΔC = {ph['dC']*1e15:.2f} fF   ΔV = {ph['deltaV']*1e3:.2f} mV"
        )
        self.info_label.setText(info)
        self.plotter.render()

    def _cache_base_positions(self):
        """Mémorise les positions d'origine pour le déplacement différentiel."""
        self._mass_pts_base  = [m.points.copy() for m in self.meshes["mass"]]
        self._rotor_pts_base = [m.points.copy() for m in self.meshes["rotor"]]
        # Correction : remettre sous forme de liste simple
        self._mass_pts_base  = self.meshes["mass"][0].points.copy()

    # ── Animation ─────────────────────────────────────────────────────────────
    def _anim_step(self):
        self.anim_t += 0.025
        p  = DESIGNS[self.design]
        mx = p["k"] * p["d0"] / p["m"] / G
        self.accel = round(np.sin(self.anim_t) * mx * 0.88, 1)
        self.slider.setValue(int(self.accel * 10))
        self.update()

    def toggle_anim(self):
        self.anim = not self.anim
        if self.anim:
            self.timer.start(30)
            self.anim_btn.setText("⏸  Stop")
        else:
            self.timer.stop()
            self.anim_btn.setText("▶  Animer")

    # ── Contrôles Qt ─────────────────────────────────────────────────────────
    def _build_controls(self):
        panel = QWidget()
        panel.setStyleSheet("""
            QWidget { background: #0f172a; color: #e2e8f0; font-family: 'Courier New'; font-size: 12px; }
            QSlider::groove:horizontal { background: #1e293b; height: 4px; border-radius: 2px; }
            QSlider::handle:horizontal { background: #3b82f6; width: 14px; height: 14px;
                                          margin: -5px 0; border-radius: 7px; }
            QPushButton { background: #1e293b; border: 1px solid #334155; border-radius: 4px;
                          padding: 4px 14px; color: #94a3b8; }
            QPushButton:hover { background: #1e3a5f; color: #60a5fa; border-color: #3b82f6; }
            QComboBox { background: #1e293b; border: 1px solid #334155; border-radius: 4px;
                        padding: 2px 8px; color: #94a3b8; }
        """)

        layout = QVBoxLayout(panel)
        layout.setContentsMargins(12, 12, 12, 12)
        layout.setSpacing(10)

        # Info
        self.info_label = QLabel("a = 0.0 g\nx = 0.000 μm")
        self.info_label.setStyleSheet("color: #94a3b8; font-size: 11px;")
        layout.addWidget(self.info_label)

        # Design selector
        row1 = QHBoxLayout()
        row1.addWidget(QLabel("Design :"))
        self.design_combo = QComboBox()
        self.design_combo.addItems(["Modèle initiale", "Modèle modifié"])
        self.design_combo.currentTextChanged.connect(self._change_design)
        row1.addWidget(self.design_combo)
        layout.addLayout(row1)

        # Slider accélération
        layout.addWidget(QLabel("Accélération (g) :"))
        p = DESIGNS[self.design]
        sl_max = int(min(p["k"] * p["d0"] / p["m"] / G * 50, 500) * 10)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.setMinimum(-sl_max)
        self.slider.setMaximum(sl_max)
        self.slider.setValue(0)
        self.slider.valueChanged.connect(self._on_slider)
        layout.addWidget(self.slider)

        self.accel_label = QLabel("0.0 g")
        self.accel_label.setStyleSheet("color: #fbbf24; font-weight: bold;")
        layout.addWidget(self.accel_label)

        # Boutons
        row2 = QHBoxLayout()
        self.anim_btn = QPushButton("▶  Animer")
        self.anim_btn.clicked.connect(self.toggle_anim)
        reset_btn = QPushButton("Reset")
        reset_btn.clicked.connect(self._reset)
        row2.addWidget(self.anim_btn)
        row2.addWidget(reset_btn)
        layout.addLayout(row2)
        layout.addStretch()

        # Intégrer dans le plotter
        self.plotter.app_window.addDockWidget(
            Qt.RightDockWidgetArea,
            self._make_dock(panel)
        )

    def _make_dock(self, widget):
        from PyQt5.QtWidgets import QDockWidget
        dock = QDockWidget("Contrôles MEMS")
        dock.setWidget(widget)
        dock.setMinimumWidth(220)
        return dock

    def _on_slider(self, val):
        self.accel = val / 10.0
        self.accel_label.setText(f"{self.accel:.1f} g")
        self.update()

    def _change_design(self, name):
        self.design = name
        self.accel  = 0.0
        self.slider.setValue(0)
        self.update()

    def _reset(self):
        self.anim = False
        self.timer.stop()
        self.anim_btn.setText("▶  Animer")
        self.accel = 0.0
        self.slider.setValue(0)
        self.update()

    # ── Lancement ─────────────────────────────────────────────────────────────
    def run(self):
        # Cache des positions de base APRÈS que PyVista a créé les maillages
        self._cache_base_positions()
        self._rotor_pts_base = [m.points.copy() for m in self.meshes["rotor"]]
        self.update()
        self.plotter.app.exec_()


# ── Point d'entrée ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    app = MEMSApp()
    app.run()
