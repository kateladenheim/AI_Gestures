#!/Users/kevinsabbe/Documents/AI_Gestures/.venv/bin/python

"""Example of Python controller for Nao robot.
   This demonstrates how to access sensors and actuators"""
   
from controller import Robot, Keyboard, Motion
import os
import json
import math
DEG2RAD = math.pi / 180.0
SCRIPT_DIR = os.path.dirname(__file__)
JOINT_META_FILE = os.path.join(SCRIPT_DIR, "nao_joint_meta.json")
GESTURE_FILE    = os.path.join(SCRIPT_DIR, "gesture_wave_hello.json")


class Nao (Robot):
    PHALANX_MAX = 8

    # load motion files
    def loadMotionFiles(self):
        self.handWave = Motion('../../motions/HandWave.motion')
        self.forwards = Motion('../../motions/Forwards50.motion')
        self.backwards = Motion('../../motions/Backwards.motion')
        self.sideStepLeft = Motion('../../motions/SideStepLeft.motion')
        self.sideStepRight = Motion('../../motions/SideStepRight.motion')
        self.turnLeft60 = Motion('../../motions/TurnLeft60.motion')
        self.turnRight60 = Motion('../../motions/TurnRight60.motion')
        self.taiChi = Motion('../../motions/TaiChi.motion')
        self.wipeForhead = Motion('../../motions/WipeForehead.motion')

    def startMotion(self, motion):
        # interrupt current motion
        if self.currentlyPlaying:
            self.currentlyPlaying.stop()

        # start new motion
        motion.play()
        self.currentlyPlaying = motion

    # the accelerometer axes are oriented as on the real robot
    # however the sign of the returned values may be opposite
    def printAcceleration(self):
        acc = self.accelerometer.getValues()
        print('----------accelerometer----------')
        print('acceleration: [ x y z ] = [%f %f %f]' % (acc[0], acc[1], acc[2]))

    # the gyro axes are oriented as on the real robot
    # however the sign of the returned values may be opposite
    def printGyro(self):
        vel = self.gyro.getValues()
        print('----------gyro----------')
        # z value is meaningless due to the orientation of the Gyro
        print('angular velocity: [ x y ] = [%f %f]' % (vel[0], vel[1]))

    def printGps(self):
        p = self.gps.getValues()
        print('----------gps----------')
        print('position: [ x y z ] = [%f %f %f]' % (p[0], p[1], p[2]))

    # the InertialUnit roll/pitch angles are equal to naoqi's AngleX/AngleY
    def printInertialUnit(self):
        rpy = self.inertialUnit.getRollPitchYaw()
        print('----------inertial unit----------')
        print('roll/pitch/yaw: [%f %f %f]' % (rpy[0], rpy[1], rpy[2]))

    def printFootSensors(self):
        fsv = []  # force sensor values

        fsv.append(self.fsr[0].getValues())
        fsv.append(self.fsr[1].getValues())

        left = []
        right = []

        newtonsLeft = 0
        newtonsRight = 0

        # The coefficients were calibrated against the real
        # robot so as to obtain realistic sensor values.
        left.append(fsv[0][2] / 3.4 + 1.5 * fsv[0][0] + 1.15 * fsv[0][1])  # Left Foot Front Left
        left.append(fsv[0][2] / 3.4 + 1.5 * fsv[0][0] - 1.15 * fsv[0][1])  # Left Foot Front Right
        left.append(fsv[0][2] / 3.4 - 1.5 * fsv[0][0] - 1.15 * fsv[0][1])  # Left Foot Rear Right
        left.append(fsv[0][2] / 3.4 - 1.5 * fsv[0][0] + 1.15 * fsv[0][1])  # Left Foot Rear Left

        right.append(fsv[1][2] / 3.4 + 1.5 * fsv[1][0] + 1.15 * fsv[1][1])  # Right Foot Front Left
        right.append(fsv[1][2] / 3.4 + 1.5 * fsv[1][0] - 1.15 * fsv[1][1])  # Right Foot Front Right
        right.append(fsv[1][2] / 3.4 - 1.5 * fsv[1][0] - 1.15 * fsv[1][1])  # Right Foot Rear Right
        right.append(fsv[1][2] / 3.4 - 1.5 * fsv[1][0] + 1.15 * fsv[1][1])  # Right Foot Rear Left

        for i in range(0, len(left)):
            left[i] = max(min(left[i], 25), 0)
            right[i] = max(min(right[i], 25), 0)
            newtonsLeft += left[i]
            newtonsRight += right[i]

        print('----------foot sensors----------')
        print('+ left ---- right +')
        print('+-------+ +-------+')
        print('|' + str(round(left[0], 1)) +
              '  ' + str(round(left[1], 1)) +
              '| |' + str(round(right[0], 1)) +
              '  ' + str(round(right[1], 1)) +
              '|  front')
        print('| ----- | | ----- |')
        print('|' + str(round(left[3], 1)) +
              '  ' + str(round(left[2], 1)) +
              '| |' + str(round(right[3], 1)) +
              '  ' + str(round(right[2], 1)) +
              '|  back')
        print('+-------+ +-------+')
        print('total: %f Newtons, %f kilograms'
              % ((newtonsLeft + newtonsRight), ((newtonsLeft + newtonsRight) / 9.81)))

    def printFootBumpers(self):
        ll = self.lfootlbumper.getValue()
        lr = self.lfootrbumper.getValue()
        rl = self.rfootlbumper.getValue()
        rr = self.rfootrbumper.getValue()
        print('----------foot bumpers----------')
        print('+ left ------ right +')
        print('+--------+ +--------+')
        print('|' + str(ll) + '  ' + str(lr) + '| |' + str(rl) + '  ' + str(rr) + '|')
        print('|        | |        |')
        print('|        | |        |')
        print('+--------+ +--------+')

    def printUltrasoundSensors(self):
        dist = []
        for i in range(0, len(self.us)):
            dist.append(self.us[i].getValue())

        print('-----ultrasound sensors-----')
        print('left: %f m, right %f m' % (dist[0], dist[1]))

    def printCameraImage(self, camera):
        scaled = 2  # defines by which factor the image is subsampled
        width = camera.getWidth()
        height = camera.getHeight()

        # read rgb pixel values from the camera
        image = camera.getImage()

        print('----------camera image (gray levels)---------')
        print('original resolution: %d x %d, scaled to %d x %f'
              % (width, height, width / scaled, height / scaled))

        for y in range(0, height // scaled):
            line = ''
            for x in range(0, width // scaled):
                gray = camera.imageGetGray(image, width, x * scaled, y * scaled) * 9 / 255  # rescale between 0 and 9
                line = line + str(int(gray))
            print(line)

    def setAllLedsColor(self, rgb):
        # these leds take RGB values
        for i in range(0, len(self.leds)):
            self.leds[i].set(rgb)

        # ear leds are single color (blue)
        # and take values between 0 - 255
        self.leds[5].set(rgb & 0xFF)
        self.leds[6].set(rgb & 0xFF)

    def setHandsAngle(self, angle):
        for i in range(0, self.PHALANX_MAX):
            clampedAngle = angle
            if clampedAngle > self.maxPhalanxMotorPosition[i]:
                clampedAngle = self.maxPhalanxMotorPosition[i]
            elif clampedAngle < self.minPhalanxMotorPosition[i]:
                clampedAngle = self.minPhalanxMotorPosition[i]

            if len(self.rphalanx) > i and self.rphalanx[i] is not None:
                self.rphalanx[i].setPosition(clampedAngle)
            if len(self.lphalanx) > i and self.lphalanx[i] is not None:
                self.lphalanx[i].setPosition(clampedAngle)

    def printHelp(self):
        print('----------nao_demo_python----------')
        print('Use the keyboard to control the robots (one at a time)')
        print('(The 3D window need to be focused)')
        print('[Up][Down]: move one step forward/backwards')
        print('[<-][->]: side step left/right')
        print('[Shift] + [<-][->]: turn left/right')
        print('[U]: print ultrasound sensors')
        print('[A]: print accelerometers')
        print('[G]: print gyros')
        print('[S]: print gps')
        print('[I]: print inertial unit (roll/pitch/yaw)')
        print('[F]: print foot sensors')
        print('[B]: print foot bumpers')
        print('[Home][End]: print scaled top/bottom camera image')
        print('[PageUp][PageDown]: open/close hands')
        print('[7][8][9]: change all leds RGB color')
        print('[0]: turn all leds off')
        print('[T]: perform Tai chi movements')
        print('[W]: wipe its forehead')
        print('[H]: print this help message')

    def findAndEnableDevices(self):
        # get the time step of the current world.
        self.timeStep = int(self.getBasicTimeStep())

        # camera
        self.cameraTop = self.getDevice("CameraTop")
        self.cameraBottom = self.getDevice("CameraBottom")
        self.cameraTop.enable(4 * self.timeStep)
        self.cameraBottom.enable(4 * self.timeStep)

        # accelerometer
        self.accelerometer = self.getDevice('accelerometer')
        self.accelerometer.enable(4 * self.timeStep)

        # gyro
        self.gyro = self.getDevice('gyro')
        self.gyro.enable(4 * self.timeStep)

        # gps
        self.gps = self.getDevice('gps')
        self.gps.enable(4 * self.timeStep)

        # inertial unit
        self.inertialUnit = self.getDevice('inertial unit')
        self.inertialUnit.enable(self.timeStep)

        # ultrasound sensors
        self.us = []
        usNames = ['Sonar/Left', 'Sonar/Right']
        for i in range(0, len(usNames)):
            self.us.append(self.getDevice(usNames[i]))
            self.us[i].enable(self.timeStep)

        # foot sensors
        self.fsr = []
        fsrNames = ['LFsr', 'RFsr']
        for i in range(0, len(fsrNames)):
            self.fsr.append(self.getDevice(fsrNames[i]))
            self.fsr[i].enable(self.timeStep)

        # foot bumpers
        self.lfootlbumper = self.getDevice('LFoot/Bumper/Left')
        self.lfootrbumper = self.getDevice('LFoot/Bumper/Right')
        self.rfootlbumper = self.getDevice('RFoot/Bumper/Left')
        self.rfootrbumper = self.getDevice('RFoot/Bumper/Right')
        self.lfootlbumper.enable(self.timeStep)
        self.lfootrbumper.enable(self.timeStep)
        self.rfootlbumper.enable(self.timeStep)
        self.rfootrbumper.enable(self.timeStep)

        # there are 7 controlable LED groups in Webots
        self.leds = []
        self.leds.append(self.getDevice('ChestBoard/Led'))
        self.leds.append(self.getDevice('RFoot/Led'))
        self.leds.append(self.getDevice('LFoot/Led'))
        self.leds.append(self.getDevice('Face/Led/Right'))
        self.leds.append(self.getDevice('Face/Led/Left'))
        self.leds.append(self.getDevice('Ears/Led/Right'))
        self.leds.append(self.getDevice('Ears/Led/Left'))

        # get phalanx motor tags
        # the real Nao has only 2 motors for RHand/LHand
        # but in Webots we must implement RHand/LHand with 2x8 motors
        self.lphalanx = []
        self.rphalanx = []
        self.maxPhalanxMotorPosition = []
        self.minPhalanxMotorPosition = []
        for i in range(0, self.PHALANX_MAX):
            self.lphalanx.append(self.getDevice("LPhalanx%d" % (i + 1)))
            self.rphalanx.append(self.getDevice("RPhalanx%d" % (i + 1)))

            # assume right and left hands have the same motor position bounds
            self.maxPhalanxMotorPosition.append(self.rphalanx[i].getMaxPosition())
            self.minPhalanxMotorPosition.append(self.rphalanx[i].getMinPosition())

        # shoulder pitch motors
        self.RShoulderPitch = self.getDevice("RShoulderPitch")
        self.LShoulderPitch = self.getDevice("LShoulderPitch")

        # keyboard
        self.keyboard = self.getKeyboard()
        self.keyboard.enable(10 * self.timeStep)

    def __init__(self):
        Robot.__init__(self)
        self.currentlyPlaying = False

        # initialize stuff
        self.findAndEnableDevices()
        self.loadMotionFiles()
        self.printHelp()
        
    def _collect_motors(self):
        """Return a list of all Motor devices and enable their position sensors."""
        motors = []
        try:
            count = self.getNumberOfDevices()
            for i in range(count):
                dev = self.getDeviceByIndex(i)
                if hasattr(dev, 'setPosition') and hasattr(dev, 'getMinPosition') and hasattr(dev, 'getMaxPosition'):
                    try:
                        ps = dev.getPositionSensor()
                        if ps is not None:
                            ps.enable(self.timeStep)
                    except Exception:
                        pass
                    motors.append(dev)
        except Exception:
            # Fallback: explicit NAO joint names
            joint_names = [
                "HeadYaw", "HeadPitch",
                "LShoulderPitch", "LShoulderRoll", "LElbowYaw", "LElbowRoll", "LWristYaw", "LHand",
                "RShoulderPitch", "RShoulderRoll", "RElbowYaw", "RElbowRoll", "RWristYaw", "RHand",
                "LHipYawPitch", "LHipRoll", "LHipPitch", "LKneePitch", "LAnklePitch", "LAnkleRoll",
                "RHipYawPitch", "RHipRoll", "RHipPitch", "RKneePitch", "RAnklePitch", "RAnkleRoll",
            ]
            for name in joint_names:
                try:
                    motors.append(self.getDevice(name))
                except Exception:
                    pass
        return motors

    def move_all_motors(self, delta, *, degrees=False, absolute=False, clip=True, velocity=None):
        """Move every motor by the same amount.

        Args:
            delta (float): Angle; radians by default (set degrees=True to use degrees).
            degrees (bool): Interpret delta as degrees if True.
            absolute (bool): If True, set all joints to delta; else add delta to current pose.
            clip (bool): Clamp to each joint's limits.
            velocity (float|None): If set, applies this rad/s velocity to all motors before moving.
        """
        if degrees:
            delta = delta * 3.141592653589793 / 180.0

        motors = getattr(self, "_cached_motors", None)
        if motors is None:
            motors = self._collect_motors()
            self._cached_motors = motors

        for m in motors:
            try:
                if velocity is not None and hasattr(m, "setVelocity"):
                    m.setVelocity(velocity)
                # Prefer actual sensor value; fall back to last target position.
                current = None
                try:
                    ps = m.getPositionSensor()
                    if ps is not None:
                        current = ps.getValue()
                except Exception:
                    pass
                if current is None:
                    try:
                        current = m.getTargetPosition()
                    except Exception:
                        current = 0.0
                target = (delta if absolute else current + delta)
                if clip:
                    try:
                        mn, mx = m.getMinPosition(), m.getMaxPosition()
                        if mn is not None and mx is not None:
                            target = max(mn, min(mx, target))
                    except Exception:
                        pass
                m.setPosition(target)
            except Exception:
                pass  # skip non-motor devices
            
    def _ensure_sensors_enabled(self, motors):
        for m in motors:
            try:
                ps = m.getPositionSensor()
                if ps is not None:
                    ps.enable(self.timeStep)
            except Exception:
                pass

    def _snapshot_positions(self, motors):
        """Return {joint_name: position_in_radians} using sensors when available."""
        # Make sure we’ve stepped at least once so sensors have values.
        try:
            if self.getTime() == 0.0:
                self.step(self.timeStep)
        except Exception:
            pass
        snapshot = {}
        for m in motors:
            try:
                name = m.getName()
            except Exception:
                name = None
            if not name:
                continue
            val = None
            try:
                ps = m.getPositionSensor()
                if ps is not None:
                    val = ps.getValue()
            except Exception:
                pass
            if val is None:
                try:
                    val = m.getTargetPosition()
                except Exception:
                    val = 0.0
            snapshot[name] = float(val)
        return snapshot

    def export_joint_meta(self, path="nao_joint_meta.json", *, degrees=True, pretty=True, print_table=True):
        """
        Collect all motor names with min, max, and current 'home' angle and
        (a) print them, and (b) write a JSON file for later use.
        """
        # Cache/collect motors
        motors = getattr(self, "_cached_motors", None)
        if motors is None:
            motors = self._collect_motors()
            self._cached_motors = motors

        # Ensure sensors are enabled & snapshot current pose as "home"
        self._ensure_sensors_enabled(motors)
        home = self._snapshot_positions(motors)

        def r2d(x): return x * 180.0 / math.pi

        meta = {"units": "degrees" if degrees else "radians", "joints": {}}
        rows = []
        for m in motors:
            try:
                name = m.getName()
            except Exception:
                continue
            try:
                mn = m.getMinPosition()
            except Exception:
                mn = None
            try:
                mx = m.getMaxPosition()
            except Exception:
                mx = None
            h = home.get(name, 0.0)

            if degrees:
                mn_out = None if mn is None else r2d(float(mn))
                mx_out = None if mx is None else r2d(float(mx))
                h_out  = r2d(float(h))
            else:
                mn_out = None if mn is None else float(mn)
                mx_out = None if mx is None else float(mx)
                h_out  = float(h)

            meta["joints"][name] = {
                "min": mn_out,
                "max": mx_out,
                "home": h_out
            }
            rows.append((name, mn_out, mx_out, h_out))

        # Write JSON file
        try:
            with open(path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2 if pretty else None)
        except Exception as e:
            print(f"[WARN] Could not write JSON to {path}: {e}")

        # Optional, print a nice table for quick copy/paste
        if print_table:
            unit = "deg" if degrees else "rad"
            name_w = max(9, max(len(n) for n, *_ in rows) if rows else 9)
            print(f"{'Joint'.ljust(name_w)}  {'min ('+unit+')':>12}  {'max ('+unit+')':>12}  {'home ('+unit+')':>12}")
            print("-" * (name_w + 40))
            for n, mn_out, mx_out, h_out in rows:
                mns = f"{mn_out:.3f}" if isinstance(mn_out, (int, float)) else "None"
                mxs = f"{mx_out:.3f}" if isinstance(mx_out, (int, float)) else "None"
                hs  = f"{h_out:.3f}"
                print(f"{n.ljust(name_w)}  {mns:>12}  {mxs:>12}  {hs:>12}")

        return meta

    def run(self):
        self.export_joint_meta("nao_joint_meta.json", degrees=True, pretty=True, print_table=True)
        #self.move_all_motors(5, degrees=True)
        key = -1
        while robot.step(self.timeStep) != -1:
            key = self.keyboard.getKey()
            if key > 0:
                break 

        


# create the Robot instance and run main loop
robot = Nao()
robot.run()
