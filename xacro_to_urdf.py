import os
from xacrodoc import XacroDoc

doc = XacroDoc.from_file("MY_XACRO_PATH.xacro")
doc.to_urdf_file("MY_OUTPUT_PATH.urdf")

# For more settings, see the documentation: https://github.com/adamheins/xacrodoc