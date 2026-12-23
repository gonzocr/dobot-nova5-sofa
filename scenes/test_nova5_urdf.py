#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on April 19 09:29:11 2025

@author: benjamin
"""
# link de github de dobot: https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4/blob/main/cra_description/urdf/nova5_robot.urdf

from importlib.machinery import SourceFileLoader
import os
from math import sin, cos, pi

import Sofa
import Sofa.Core
# from RobotGUI import RobotGUI
import numpy as np
import sys
from pathlib import Path
import threading

# [AGREGAR] Asegurar que Python encuentre xacro_loader.py en esta misma carpeta (scenes/)
SCENE_DIR = os.path.dirname(os.path.abspath(__file__))
if SCENE_DIR not in sys.path:
    sys.path.insert(0, SCENE_DIR)

# [AGREGAR] Importar la función que lee el .urdf/.xacro
from xacro_loader_test import load_robot_from_xacro


# [MODIFICAR] Usar SCENE_DIR y apuntar al archivo .urdf que copiaste
MESH_DIR = os.path.abspath(os.path.join(SCENE_DIR, '..', 'meshes', 'arm'))
URDF_PATH = os.path.abspath(os.path.join(SCENE_DIR, '..', 'urdf', 'nova5_robot.urdf'))

# [ELIMINAR] Estas rutas manuales ya no se necesitan porque salen de nova5_robot.urdf:
# initAngles = [0., 0., 0., 0., 0., 0., 0.]
# basePath     = MESH_DIR + '/' + 'base_link.STL'
# shoulderPath = MESH_DIR + '/' + 'Link1.STL'
# armPath      = MESH_DIR + '/' + 'Link2.STL'
# elbowPath    = MESH_DIR + '/' + 'Link3.STL'
# forearmPath  = MESH_DIR + '/' + 'Link4.STL'
# wristPath    = MESH_DIR + '/' + 'Link5.STL'
# handPath     = MESH_DIR + '/' + 'Link6.STL'


class CircularTrajectoryController(Sofa.Core.Controller):

    def __init__(self, robot, speed = 10):
        super().__init__()
        self.robot = robot
        self.speed = speed
        self.t = 0

    def onAnimateBeginEvent(self, event):
        dt = event['dt']
        self.t += dt * self.speed

        angles = list(self.robot.angles.value)

        angles[0] = 0.5 * np.sin(self.t)
        angles[1] = 0.5 * np.sin(self.t)
        angles[2] = 0.5 * np.cos(self.t)
        angles[3] = 0.5 * np.cos(self.t)
        angles[4] = 0.5 * np.sin(self.t)
        angles[5] = 1.4 * np.sin(self.t) + np.cos(self.t)

        self.robot.angles.value = angles


class ManualArmController(Sofa.Core.Controller):
    """Permite mover cada una de las 6 juntas con sliders y/o teclado (Ctrl + tecla)."""

    def __init__(self, robot, step_deg=5.0, use_sliders=True, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.robot = robot
        self.step_rad = np.deg2rad(step_deg)
        self.target_angles = [float(a) for a in robot.angles.value]
        self.active_joint = 0

        self.joint_names = [
            'Joint 1 (Hombro)',
            'Joint 2 (Brazo)',
            'Joint 3 (Codo)',
            'Joint 4 (Antebrazo)',
            'Joint 5 (Muñeca)',
            'Joint 6 (Mano)',
        ]

        # Lee los límites configurados en createRobot (en radianes)
        self.limits = [
            (
                float(robot.getData(f'minAngles{i + 1}').value),
                float(robot.getData(f'maxAngles{i + 1}').value),
            )
            for i in range(6)
        ]

        if use_sliders:
            threading.Thread(target=self._launch_sliders, daemon=True).start()

    def _launch_sliders(self):
        try:
            import tkinter as tk

            root = tk.Tk()
            root.title("Control Manual - Dobot Nova 5")
            root.geometry("400x430")
            sliders = []

            for i, (min_r, max_r) in enumerate(self.limits):
                row = tk.Frame(root)
                row.pack(fill='x', padx=10, pady=5)

                tk.Label(row, text=self.joint_names[i], width=18, anchor='w').pack(side='left')
                slider = tk.Scale(
                    row,
                    from_=int(round(np.rad2deg(min_r))),
                    to=int(round(np.rad2deg(max_r))),
                    orient='horizontal',
                    resolution=1,
                    command=lambda val, idx=i: self._on_slider_move(idx, val),
                )
                slider.set(int(round(np.rad2deg(self.target_angles[i]))))
                slider.pack(side='right', fill='x', expand=True)
                sliders.append(slider)

            def reset_pose():
                for i, slider in enumerate(sliders):
                    slider.set(0)
                    self.target_angles[i] = 0.0

            tk.Button(root, text="Reiniciar todas las juntas (0°)", command=reset_pose).pack(pady=12)
            root.mainloop()
        except Exception as e:
            print(f"[ManualArmController] No se pudieron abrir los sliders ({e}); usa Ctrl + teclas en runSofa.")

    def _on_slider_move(self, idx, val):
        self.target_angles[idx] = np.deg2rad(float(val))

    def onAnimateBeginEvent(self, event):
        self.robot.angles.value = list(self.target_angles)

    def onKeypressedEvent(self, event):
        # En runSofa mantén Ctrl + tecla: 1-6 elige junta, w/s (o +/-) gira, r reinicia
        key = event['key']
        if key in ['1', '2', '3', '4', '5', '6']:
            self.active_joint = int(key) - 1
            print(f"[ManualArmController] Activa: {self.joint_names[self.active_joint]}")
        elif key in ['w', 'W', '+']:
            lo, hi = self.limits[self.active_joint]
            self.target_angles[self.active_joint] = float(
                np.clip(self.target_angles[self.active_joint] + self.step_rad, lo, hi)
            )
        elif key in ['s', 'S', '-']:
            lo, hi = self.limits[self.active_joint]
            self.target_angles[self.active_joint] = float(
                np.clip(self.target_angles[self.active_joint] - self.step_rad, lo, hi)
            )
        elif key in ['r', 'R']:
            self.target_angles = [0.0] * len(self.target_angles)


def addVisu(node, index, filename, translation=[0, 0, 0], rotation=[0, 0, 0], color = [0.5, 0.5, 0.5, 1.]):
    if filename is None:
        return

    visu = node.addChild('Visu' + str(index))
    visu.addObject('MeshSTLLoader', name='loader', filename=filename, translation=translation, rotation=rotation, scale3d=[1e0, 1e0, 1e0])
    visu.addObject('MeshTopology', src='@loader')
    visu.addObject('OglModel', color = color)
    visu.addObject('RigidMapping')

    return


def addPart(node, name, index, filename1, filename2=None, translation=[0, 0, 0], rotation=[0, 0, 0], color = [0.5, 0.5, 0.5, 1.]):
    part = node.addChild(name)
    part.addObject('MechanicalObject', template='Rigid3', position=[0, 0, 0, 0, 0, 0, 1])
    part.addObject('RigidMapping', index=index, globalToLocalCoords=False)
    addVisu(part, 1, filename1, translation=translation, rotation=rotation, color = color)
    addVisu(part, 2, filename2, translation=translation, rotation=rotation, color = color)

    return part


def addCenter(node, name,
              parentIndex, childIndex,
              posOnParent, posOnChild,
              articulationProcess,
              isTranslation, isRotation, axis,
              articulationIndex):
    center = node.addChild(name)
    center.addObject('ArticulationCenter', parentIndex=parentIndex, childIndex=childIndex, posOnParent=posOnParent,
                     posOnChild=posOnChild, articulationProcess=articulationProcess)

    articulation = center.addChild('Articulation')
    articulation.addObject('Articulation', translation=isTranslation, rotation=isRotation, rotationAxis=axis,
                           articulationIndex=articulationIndex)

    return center


# [MODIFICAR] Agregar el parámetro 'robot_model' para recibir los datos del .urdf
def createRobot(node, robot_model, name='Robot', translation=[0, 0, 0], initConfiguration=None,
                withSolver=False, inverse=False, withSoftPart=True, withEffector=True):

    # [AGREGAR] Extraer listas de piezas y juntas cargadas desde xacro_loader.py
    parts = robot_model['parts']
    joints = robot_model['joints']
    n_parts = len(parts)
    n_joints = len(joints)

    # [MODIFICAR] Generar 'positions' y 'initAngles' automáticamente (en vez de escribirlos a mano)
    # [ELIMINAR] Lista fija anterior de 8 positions e initAngles = [0, 0, 2.8, 0.35, 0, 0, 0]
    positions = [[0, 0, 0, 0, 0, 0, 1] for _ in range(n_parts)]
    initAngles = [0.0] * n_joints
    initEffectorPosition = None

    # Robot node
    robot = node.addChild(name)
    if withSolver:
        robot.addObject('EulerImplicitSolver', rayleighMass=0.01, rayleighStiffness=0.01)
        robot.addObject('SparseLDLSolver', template='CompressedRowSparseMatrixd')
        robot.addObject('GenericConstraintCorrection')

    robot.addData('angles', initAngles, None, 'angle of articulations in radian', '', 'vector<float>')
    robot.addData('packetOut', [0, 0, 0, 0], None, 'angle of articulations in degree', '',
                  'vector<int>')

    # [MODIFICAR] Leer los límites angulares desde el .urdf (se mantienen los nombres minAngles1..6 y maxAngles1..6)
    # [ELIMINAR] Lista manual anterior: joint_limits_deg = [360, 180, 180, 360, 360, 360, 360]
    for i, j in enumerate(joints, start=1):
        robot.addData('minAngles' + str(i), float(j['lower']), None, 'min angle of ' + j['name'], '', 'float')
        robot.addData('maxAngles' + str(i), float(j['upper']), None, 'max angle of ' + j['name'], '', 'float')

    # Articulations node
    articulations = robot.addChild('Articulations')
    articulations.addObject('MechanicalObject', name='dofs', template='Vec1',
                            rest_position=robot.getData('angles').getLinkPath(), position=initAngles)
    articulations.addObject('ArticulatedHierarchyContainer')
    articulations.addObject('UniformMass', totalMass=10)

    # Rigid
    rigid = articulations.addChild('Rigid')
    # [MODIFICAR] Usar 'position=positions' en vez de 'position=positions[0:7]'
    rigid.addObject('MechanicalObject', name='dofs', template='Rigid3', showObject=True, showObjectScale=0.08,
                    position=positions,
                    translation=translation)
    rigid.addObject('ArticulatedSystemMapping', input1=articulations.dofs.getLinkPath(),
                    output=rigid.dofs.getLinkPath())

    visu = rigid.addChild('Visu')

    # [MODIFICAR] Cargar automáticamente las piezas visuales con un ciclo for
    # [ELIMINAR] Las 7 llamadas manuales a addPart(visu, 'Base', ...), ..., addPart(visu, 'hand', ...)
    for p in parts:
        addPart(
            visu,
            p['name'],
            p['index'],
            p['mesh_path'],
            rotation=p['rotation'],
            translation=p['translation'],
            color=p['color'],
        )

    # Center of articulations
    centers = articulations.addChild('ArticulationsCenters')

    # [MODIFICAR] Crear automáticamente las juntas con un ciclo for
    # [ELIMINAR] Las 6 llamadas manuales a addCenter(centers, 'Joint1', ...), ..., addCenter(centers, 'Joint6', ...)
    for j in joints:
        addCenter(
            centers,
            j['name'],
            j['parentIndex'],
            j['childIndex'],
            j['posOnParent'],
            j['posOnChild'],
            0, 0, 1,
            j['axis'],
            j['articulationIndex'],
        )

    # [MODIFICAR] Usar range(n_joints) en vez de range(7) para coincidir con el largo de initAngles
    articulations.addObject('RestShapeSpringsForceField', stiffness=1e10, points=list(range(n_joints)))

    return robot


def createScene(rootNode):

    rootNode.addObject('BackgroundSetting', color=[1, 1, 1, 1])

    rootNode.addObject('RequiredPlugin', name='ExternalPlugins',
                       pluginName=['SoftRobots', 'SoftRobots.Inverse'])
    rootNode.addObject('FreeMotionAnimationLoop')
    rootNode.addObject('BlockGaussSeidelConstraintSolver', maxIterations=1000, tolerance=1e-8)
    simulation = rootNode.addChild('Simulation')

    # [AGREGAR] Cargar el modelo geométrico y cinemático desde nova5_robot.urdf
    robot_model = load_robot_from_xacro(URDF_PATH, MESH_DIR)

    # [MODIFICAR] Pasar 'robot_model' a createRobot
    robot = createRobot(simulation, robot_model=robot_model, withSolver=True)
    # robot.addObject(RobotGUI(robot=robot, initAngles=initAngles))

    # robot.addObject(CircularTrajectoryController(robot))
    robot.addObject(ManualArmController(robot=robot, step_deg=5.0, use_sliders=True))

    rootNode.addObject(
                'InteractiveCamera',
                name="cam",
                position=[0, -1.8, 0.6],
                lookAt=[0, 0, 0.5],
                )

    return