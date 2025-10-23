execute_process(COMMAND "/home/lin/ppo_mlt_ws/build/turtlebot3_custom/catkin_generated/python_distutils_install.sh" RESULT_VARIABLE res)

if(NOT res EQUAL 0)
  message(FATAL_ERROR "execute_process(/home/lin/ppo_mlt_ws/build/turtlebot3_custom/catkin_generated/python_distutils_install.sh) returned error code ")
endif()
