cmake_minimum_required(VERSION 3.16)
project(edge_voice_service LANGUAGES CXX)

enable_testing()
add_subdirectory(../alarm-service alarm-service EXCLUDE_FROM_ALL)
add_executable(edge-voice-dialog dialog.cpp)
target_link_libraries(edge-voice-dialog PRIVATE edge_alarm_core)

find_package(Python3 COMPONENTS Interpreter REQUIRED)
add_test(NAME edge_voice_dialog COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/test_dialog.py $<TARGET_FILE:edge-voice-dialog>)
