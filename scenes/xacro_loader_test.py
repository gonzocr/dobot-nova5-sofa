#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
xacro_loader.py

Lee un archivo .urdf o .xacro de un brazo serial (ej. DOBOT Nova 5) y lo
traduce a las estructuras que necesita SOFA (ArticulatedSystemMapping + MeshSTLLoader):
  - 'parts': mallas visuales (.STL), traslaciones, rotaciones [rx, ry, rz] en grados y colores.
  - 'joints': juntas móviles con posOnParent, posOnChild, eje de giro y límites en radianes.
"""

import os
import re
import subprocess
import xml.etree.ElementTree as ET
import numpy as np


# =============================================================================
# 1. UTILIDADES MATEMÁTICAS (RPY <-> Matriz de rotación 3x3)
# =============================================================================

def rpy_to_rotmat(roll, pitch, yaw):
    """
    Convierte ángulos RPY (radianes) del estándar URDF a una matriz 3x3.
    Orden estándar en URDF: R = Rz(yaw) @ Ry(pitch) @ Rx(roll).
    """
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)

    Rx = np.array([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=float)
    Ry = np.array([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=float)
    Rz = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=float)
    return Rz @ Ry @ Rx


def rotmat_to_euler_xyz_deg(R):
    """
    Convierte una matriz 3x3 a ángulos [rx, ry, rz] en grados compatibles con
    el parámetro 'rotation' de MeshSTLLoader en SOFA.
    """
    sy = -np.clip(R[2, 0], -1.0, 1.0)
    ry = np.arcsin(sy)

    if abs(np.cos(ry)) > 1e-6:
        rx = np.arctan2(R[2, 1], R[2, 2])
        rz = np.arctan2(R[1, 0], R[0, 0])
    else:
        # Caso especial cuando ry se acerca a +-90° (gimbal lock)
        rx = np.arctan2(-R[1, 2], R[1, 1])
        rz = 0.0

    return [float(np.rad2deg(rx)), float(np.rad2deg(ry)), float(np.rad2deg(rz))]


def make_transform(xyz, rpy):
    """Construye una matriz homogénea 4x4 a partir de traslación xyz y ángulos rpy."""
    T = np.eye(4, dtype=float)
    T[:3, :3] = rpy_to_rotmat(*rpy)
    T[:3, 3] = np.array(xyz, dtype=float)
    return T


def _parse_vec(text, default):
    """Convierte una cadena tipo '0.0 -0.135 0.33' en una lista de floats."""
    if not text or not text.strip():
        return list(default)
    return [float(v) for v in text.strip().split()]


# =============================================================================
# 2. LECTURA DE .URDF / EXPANSIÓN DE .XACRO Y BÚSQUEDA DE MALLAS .STL
# =============================================================================

def _expand_xacro_to_xml(file_path):
    """
    Si el archivo termina en .urdf lo lee directo como XML.
    Si termina en .xacro intenta expandirlo con la librería/comando xacro;
    si no hay macros '${...}', lo lee como XML plano.
    """
    file_path = os.path.abspath(file_path)
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"[xacro_loader] No se encontró el archivo: {file_path}")

    if file_path.lower().endswith('.xacro'):
        # Intento 1: módulo Python 'xacro'
        try:
            import xacro
            doc = xacro.process_file(file_path)
            return doc.toxml()
        except ImportError:
            pass
        except Exception as e:
            print(f"[xacro_loader] Aviso al procesar con módulo xacro: {e}")

        # Intento 2: comando CLI 'xacro'
        try:
            res = subprocess.run(
                ['xacro', file_path],
                capture_output=True, text=True, check=True
            )
            return res.stdout
        except FileNotFoundError:
            print("[xacro_loader] Comando 'xacro' no encontrado; se leerá como XML directo.")
        except subprocess.CalledProcessError as e:
            print(f"[xacro_loader] Error ejecutando CLI xacro: {e.stderr}")

    with open(file_path, 'r', encoding='utf-8') as f:
        xml_text = f.read()

    if '${' in xml_text:
        raise RuntimeError(
            "[xacro_loader] El archivo contiene expresiones '${...}' sin expandir.\n"
            "Instala xacro en un venv o mediante ROS 2 para compilarlo a .urdf."
        )
    return xml_text


def _resolve_mesh_path(urdf_mesh_uri, mesh_dir):
    """
    Traduce rutas URDF como 'package://cra_description/meshes/nova5/Link1.STL'
    a la ruta real dentro de tu carpeta local mesh_dir (sin importar mayúsculas).
    """
    if not urdf_mesh_uri:
        return None

    clean_uri = re.sub(r'^(package://[^/]+/|file://)', '', urdf_mesh_uri.strip())
    filename = os.path.basename(clean_uri)

    # Búsqueda directa
    direct = os.path.join(mesh_dir, filename)
    if os.path.isfile(direct):
        return direct

    # Búsqueda insensible a mayúsculas/minúsculas (.stl vs .STL)
    target_lower = filename.lower()
    for root_dir, _, files in os.walk(mesh_dir):
        for fname in files:
            if fname.lower() == target_lower:
                return os.path.join(root_dir, fname)

    print(f"[xacro_loader] ADVERTENCIA: No se encontró la malla '{filename}' en {mesh_dir}")
    return None


# =============================================================================
# 3. FUNCIÓN PRINCIPAL: ARMAR DICCIONARIO COMPATIBLE CON SOFA
# =============================================================================

def load_robot_from_xacro(xacro_path, mesh_dir):
    """
    Parsea un archivo .urdf o .xacro y retorna:
      {
          'parts':  [{'name', 'index', 'mesh_path', 'translation', 'rotation', 'color'}, ...],
          'joints': [{'name', 'parentIndex', 'childIndex', 'posOnParent',
                      'posOnChild', 'axis', 'articulationIndex', 'lower', 'upper'}, ...]
      }
    """
    xml_text = _expand_xacro_to_xml(xacro_path)
    root = ET.fromstring(xml_text)

    # --- Materiales globales definidos en la raíz <robot> (opcional) ---
    global_materials = {}
    for mat_el in root.findall('material'):
        mat_name = mat_el.attrib.get('name')
        color_el = mat_el.find('color')
        if mat_name and color_el is not None:
            rgba = _parse_vec(color_el.attrib.get('rgba'), [0.5, 0.5, 0.5, 1.0])
            if len(rgba) == 4:
                global_materials[mat_name] = rgba

    # --- Leer todos los <link> ---
    links_raw = {}
    for link_el in root.findall('link'):
        name = link_el.attrib['name']
        visual_el = link_el.find('visual')
        mesh_uri, vis_xyz, vis_rpy, rgba = None, [0, 0, 0], [0, 0, 0], None

        if visual_el is not None:
            orig = visual_el.find('origin')
            if orig is not None:
                vis_xyz = _parse_vec(orig.attrib.get('xyz'), [0, 0, 0])
                vis_rpy = _parse_vec(orig.attrib.get('rpy'), [0, 0, 0])

            mesh_el = visual_el.find('./geometry/mesh')
            if mesh_el is not None:
                mesh_uri = mesh_el.attrib.get('filename')

            mat_el = visual_el.find('material')
            if mat_el is not None:
                color_el = mat_el.find('color')
                if color_el is not None:
                    rgba = _parse_vec(color_el.attrib.get('rgba'), [0.5, 0.5, 0.5, 1.0])
                elif mat_el.attrib.get('name') in global_materials:
                    rgba = global_materials[mat_el.attrib['name']]

        links_raw[name] = {
            'name': name,
            'mesh_path': _resolve_mesh_path(mesh_uri, mesh_dir),
            'vis_xyz': vis_xyz,
            'vis_rpy': vis_rpy,
            'rgba': rgba,
        }

    # --- Leer todos los <joint> ---
    joints_by_parent = {}
    child_links = set()
    for joint_el in root.findall('joint'):
        jtype = joint_el.attrib.get('type', 'fixed')
        parent = joint_el.find('parent').attrib['link']
        child = joint_el.find('child').attrib['link']

        orig = joint_el.find('origin')
        xyz = _parse_vec(orig.attrib.get('xyz'), [0, 0, 0]) if orig is not None else [0, 0, 0]
        rpy = _parse_vec(orig.attrib.get('rpy'), [0, 0, 0]) if orig is not None else [0, 0, 0]

        axis_el = joint_el.find('axis')
        axis = _parse_vec(axis_el.attrib.get('xyz'), [0, 0, 1]) if axis_el is not None else [0, 0, 1]

        limit_el = joint_el.find('limit')
        if limit_el is not None and 'lower' in limit_el.attrib and 'upper' in limit_el.attrib:
            lower = float(limit_el.attrib['lower'])
            upper = float(limit_el.attrib['upper'])
        else:
            # Para juntas 'continuous' o sin <limit>, usamos +-360°
            lower, upper = -2.0 * np.pi, 2.0 * np.pi

        jdata = {
            'name': joint_el.attrib['name'],
            'type': jtype,
            'parent': parent,
            'child': child,
            'xyz': xyz,
            'rpy': rpy,
            'axis': axis,
            'lower': lower,
            'upper': upper,
        }
        joints_by_parent.setdefault(parent, []).append(jdata)
        child_links.add(child)

    # --- Encontrar el eslabón raíz (no es hijo de ninguna junta) ---
    root_candidates = [name for name in links_raw if name not in child_links]
    if not root_candidates:
        raise ValueError("[xacro_loader] No se pudo determinar el eslabón raíz en el URDF/Xacro.")
    current_link = next((n for n in root_candidates if n in joints_by_parent), root_candidates[0])

    # Colores alternados azul/gris (parecidos a tu test_stl.py) si el URDF no trae color
    default_colors = [
        [0.0, 0.4, 0.6, 1.0],
        [0.4, 0.4, 0.4, 1.0],
    ]

    # Rotación acumulada respecto al mundo (en SOFA todos los Rigid3 parten sin rotar en q=0)
    R_body = np.eye(3, dtype=float)
    # Transformación acumulada cuando aparecen juntas 'fixed' intermedias
    T_rel = np.eye(4, dtype=float)

    # Saltar marcos virtuales iniciales sin malla (ej. 'world' -> fixed -> 'base_link')
    while links_raw[current_link]['mesh_path'] is None and current_link in joints_by_parent:
        fixed_j = next(
            (item for item in joints_by_parent[current_link] if item['type'] == 'fixed'),
            None,
        )
        if fixed_j is None:
            break
        T_fj = make_transform(fixed_j['xyz'], fixed_j['rpy'])
        R_body = R_body @ T_fj[:3, :3]
        current_link = fixed_j['child']

    parts = []
    joints = []

    def _register_part(link_name, body_idx, R_frame):
        lk = links_raw[link_name]
        R_vis = R_frame @ rpy_to_rotmat(*lk['vis_rpy'])
        t_vis = R_frame @ np.array(lk['vis_xyz'], dtype=float)
        color = lk['rgba'] if (lk['rgba'] is not None and len(lk['rgba']) == 4) else default_colors[body_idx % 2]
        parts.append({
            'name': link_name,
            'index': body_idx,
            'mesh_path': lk['mesh_path'],
            'translation': [float(v) for v in t_vis],
            'rotation': rotmat_to_euler_xyz_deg(R_vis),
            'color': color,
        })

    # Registrar la base (índice 0)
    _register_part(current_link, 0, R_body)
    parent_body_idx = 0

    # Recorrer la cadena cinemática eslabón por eslabón
    while current_link in joints_by_parent:
        outgoing = joints_by_parent[current_link]
        j = next((item for item in outgoing if item['type'] in ('revolute', 'continuous')), outgoing[0])
        T_j = make_transform(j['xyz'], j['rpy'])

        if j['type'] == 'fixed':
            # Acumular junta fija sin crear un slider ni un grado de libertad extra
            T_rel = T_rel @ T_j
            current_link = j['child']
            continue

        if j['type'] in ('revolute', 'continuous'):
            T_total = T_rel @ T_j
            t_total = T_total[:3, 3]
            R_total = T_total[:3, :3]

            # Posición y eje convertidos al marco alineado al mundo que usa SOFA
            pos_on_parent = R_body @ t_total
            R_child = R_body @ R_total
            axis_sofa = R_child @ np.array(j['axis'], dtype=float)
            axis_norm = np.linalg.norm(axis_sofa)
            if axis_norm > 1e-9:
                axis_sofa = axis_sofa / axis_norm

            child_body_idx = parent_body_idx + 1
            art_idx = len(joints)

            joints.append({
                'name': j['name'],
                'parentIndex': parent_body_idx,
                'childIndex': child_body_idx,
                'posOnParent': [float(v) for v in pos_on_parent],
                'posOnChild': [0.0, 0.0, 0.0],
                'axis': [float(v) for v in axis_sofa],
                'articulationIndex': art_idx,
                'lower': j['lower'],
                'upper': j['upper'],
            })

            _register_part(j['child'], child_body_idx, R_child)

            R_body = R_child
            T_rel = np.eye(4, dtype=float)
            parent_body_idx = child_body_idx
            current_link = j['child']
        else:
            break

    print(
        f"[xacro_loader] Cargado '{os.path.basename(xacro_path)}': "
        f"{len(parts)} piezas, {len(joints)} juntas móviles."
    )
    return {'parts': parts, 'joints': joints}


# =============================================================================
# 4. PRUEBA RÁPIDA EN TERMINAL (sin abrir SOFA)
# =============================================================================

if __name__ == '__main__':
    scene_dir = os.path.dirname(os.path.abspath(__file__))
    mesh_dir_test = os.path.abspath(os.path.join(scene_dir, '..', 'meshes', 'arm'))
    urdf_path_test = os.path.abspath(os.path.join(scene_dir, '..', 'urdf', 'nova5_robot.urdf'))

    model = load_robot_from_xacro(urdf_path_test, mesh_dir_test)
    print("\n--- PIEZAS ---")
    for p in model['parts']:
        print(f"  [{p['index']}] {p['name']}: {os.path.basename(p['mesh_path'] or 'SIN_MALLA')} | rot={np.round(p['rotation'], 2).tolist()}")
    print("\n--- JUNTAS ---")
    for j in model['joints']:
        lim_deg = [round(float(np.rad2deg(j['lower'])), 1), round(float(np.rad2deg(j['upper'])), 1)]
        print(f"  [{j['articulationIndex']}] {j['name']}: pos={np.round(j['posOnParent'], 4).tolist()} | axis={np.round(j['axis'], 3).tolist()} | lim={lim_deg}°")