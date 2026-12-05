from glob import glob
import os

from setuptools import find_packages, setup

package_name = 'vision_project'


def model_data():
    """Keep source and installed-space model loading identical, including optional local checkpoints."""
    result = []
    for component in ('CLIP', 'DINOv3', 'fastsam', 'octmae', 'sam2', 'sam3', 'FoundationPose', 'hand_skeleton'):
        for folder, directories, files in os.walk(os.path.join('model', component)):
            directories[:] = [name for name in directories if name not in ('.git', '__pycache__', 'build', 'dist')]
            paths = [os.path.join(folder, name) for name in files if not name.endswith(('.pyc', '.DS_Store'))]
            if paths:
                result.append((os.path.join('share', package_name, folder), paths))
    return result


def robot_data():
    """Install the collision models and their licenses beside the calibration resources."""
    result = []
    for folder, _, files in os.walk(os.path.join('resource', 'robot')):
        paths = [os.path.join(folder, name) for name in files]
        if paths:
            result.append((os.path.join('share', package_name, folder), paths))
    return result


setup(
    name=package_name,
    version='0.0.0',
    packages=find_packages(exclude=['test']),
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        # isfile: --symlink-install 빌드 폴더에 남은 지운 파일의 끊긴 링크(예: inventory.json)는 빼기
        (os.path.join('share', package_name, 'resource'),
         [path for path in glob('resource/*.npy')+glob('resource/*.json') if os.path.isfile(path)]),
        (os.path.join('share', package_name, 'resource', 'mesh'), glob('resource/mesh/*.ply')),
        (os.path.join('share', package_name), ['requirements.txt']),
        (os.path.join('share', package_name, 'launch'), glob('launch/*.launch.py')),
    ]+model_data()+robot_data(),
    install_requires=['setuptools'],
    zip_safe=False,
    maintainer='ms-07',
    maintainer_email='ms-07@todo.todo',
    description='Calibrated M0609/RG2 RGB-D detection and OctMAE / DINOv3 grasp planning and execution',
    license='Apache-2.0',
    extras_require={
        'test': [
            'pytest',
        ],
    },
    entry_points={
        'console_scripts': [
            'detection = vision_project.detection:main',
            'detect_obj = vision_project.detect_obj:main',
            'worker = vision_project.worker:main',
            'mesh_check = vision_project.mesh_check:main',
            'place = vision_project.place:main',
            'supervisor = vision_project.supervisor:main',
            'emergency = vision_project.emergency:main',
            'bridge = vision_project.bridge:main',
            'restock = vision_project.restock:main',
        ],
    },
)
