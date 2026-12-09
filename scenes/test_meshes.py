import os
import Sofa

MESH_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', 'meshes', 'arm'))

def createScene(rootNode):
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.IO.Mesh')
    rootNode.addObject('RequiredPlugin', name='Sofa.Component.Visual')
    rootNode.addObject('RequiredPlugin', name='Sofa.GL.Component.Rendering3D')

    # Referencia visual de ejes (X rojo, Y verde, Z azul) y grilla de 1 metro
    rootNode.addObject('OglGrid', nbSubdiv=10, size=1.0)
    rootNode.addObject('OglLineAxis', size=0.3)

    for name in ['base_link.STL', 'Link1.STL']:
        part = rootNode.addChild(name.split('.')[0])
        part.addObject('MeshSTLLoader', name='loader', filename=os.path.join(MESH_DIR, name))
        part.addObject('OglModel', name='visual', src='@loader')

    return rootNode