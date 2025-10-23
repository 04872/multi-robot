from distutils.core import setup
from catkin_pkg.python_setup import generate_distutils_setup

# fetch values from package.xml
setup_args = generate_distutils_setup(
    packages=['turtlebot3_custom', 'turtlebot3_custom.config','turtlebot3_custom.environments', 
              'turtlebot3_custom.networks', 'turtlebot3_custom.training', 'turtlebot3_custom.utils'],
    package_dir={'': '.'},  
)

setup(**setup_args)