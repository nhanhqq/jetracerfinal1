#!/usr/bin/env bash
# Install ROS Melodic and the runtime/build dependencies used by the JetRacer
# LiDAR + SLAM + RViz workflow on Ubuntu 18.04 (including JetPack 4 ARM64).
set -euo pipefail

if [[ "$(. /etc/os-release && echo "${VERSION_ID:-}")" != "18.04" ]]; then
  echo "This installer targets Ubuntu 18.04 / JetPack 4 (ROS Melodic)." >&2
  exit 1
fi
if [[ "$(dpkg --print-architecture)" != "arm64" && "$(dpkg --print-architecture)" != "amd64" ]]; then
  echo "Unsupported architecture: $(dpkg --print-architecture)" >&2
  exit 1
fi

export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y --no-install-recommends ca-certificates curl gnupg2 lsb-release
install -d -m 0755 /etc/apt/keyrings
curl -fsSL https://raw.githubusercontent.com/ros/rosdistro/master/ros.key \
  | gpg --dearmor --yes -o /etc/apt/keyrings/ros-archive-keyring.gpg
echo "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu bionic main" \
  > /etc/apt/sources.list.d/ros1-latest.list
apt-get update
apt-get install -y --no-install-recommends \
  ros-melodic-ros-base \
  ros-melodic-rviz \
  ros-melodic-rplidar-ros \
  ros-melodic-slam-gmapping \
  ros-melodic-map-server \
  ros-melodic-tf \
  ros-melodic-robot-state-publisher \
  ros-melodic-joint-state-publisher \
  ros-melodic-robot-localization \
  ros-melodic-robot-pose-ekf \
  ros-melodic-gscam \
  ros-melodic-camera-info-manager \
  ros-melodic-teleop-twist-keyboard \
  python-rosdep python-rosinstall python-rosinstall-generator python-wstool \
  python-catkin-tools build-essential

if ! grep -qF 'source /opt/ros/melodic/setup.bash' /root/.bashrc 2>/dev/null; then
  echo 'source /opt/ros/melodic/setup.bash' >> /root/.bashrc
fi
rosdep init 2>/dev/null || true
rosdep update --rosdistro melodic

WS=/root/catkin_ws
mkdir -p "$WS/src"
if [[ ! -d "$WS/src/jetracer/.git" ]]; then
  git clone --depth 1 https://github.com/waveshare/jetracer_ros.git "$WS/src/jetracer"
fi

# The upstream package provides slam.launch, which starts the JetRacer base,
# RPLIDAR and CSI camera, plus GMapping. The guide also asks for
# view_slam.launch; upstream does not ship it, so supply the RViz entry point.
mkdir -p "$WS/src/jetracer/launch"
cat > "$WS/src/jetracer/launch/view_slam.launch" <<'EOF'
<launch>
  <node pkg="rviz" type="rviz" name="rviz" args="-d $(find jetracer)/config/view_slam.rviz" output="screen" />
</launch>
EOF
mkdir -p "$WS/src/jetracer/config"
cat > "$WS/src/jetracer/config/view_slam.rviz" <<'EOF'
Panels:
  - Class: rviz/Displays
    Help Height: 78
    Name: Displays
    Property Tree Widget:
      Expanded: { }
      Splitter Ratio: 0.5
    Tree Height: 500
  - Class: rviz/Selection
    Name: Selection
  - Class: rviz/Tool Properties
    Expanded: { }
    Name: Tool Properties
    Splitter Ratio: 0.588679
  - Class: rviz/Views
    Expanded: { }
    Name: Views
    Splitter Ratio: 0.5
Visualization Manager:
  Class: ""
  Displays:
    - Class: rviz/Grid
      Enabled: true
      Name: Grid
      Plane: XY
      Reference Frame: <Fixed Frame>
    - Class: rviz/Map
      Enabled: true
      Name: Map
      Topic: /map
    - Class: rviz/LaserScan
      Enabled: true
      Name: LaserScan
      Topic: /scan
    - Class: rviz/TF
      Enabled: true
      Name: TF
  Enabled: true
  Global Options:
    Fixed Frame: map
    Frame Rate: 30
  Name: root
  Tools:
    - Class: rviz/Interact
    - Class: rviz/MoveCamera
    - Class: rviz/Select
  Views:
    Current:
      Class: rviz/Orbit
      Distance: 10
      Focal Point: {X: 0, Y: 0, Z: 0}
      Name: Current View
      Target Frame: <Fixed Frame>
      Value: Orbit (rviz)
EOF

export ROS_DISTRO=melodic
set +u
source /opt/ros/melodic/setup.bash
set -u
rosdep install --from-paths "$WS/src" --ignore-src --rosdistro melodic -r -y
cd "$WS"
catkin_make

if ! grep -qF 'source /root/catkin_ws/devel/setup.bash' /root/.bashrc; then
  echo 'source /root/catkin_ws/devel/setup.bash' >> /root/.bashrc
fi

echo 'ROS Melodic, the Waveshare JetRacer ROS package, RPLIDAR, GMapping, map_server and RViz are installed.'
echo 'Use: source /opt/ros/melodic/setup.bash && source /root/catkin_ws/devel/setup.bash'
echo 'Then: roslaunch jetracer slam.launch; in another terminal: roslaunch jetracer view_slam.launch'
