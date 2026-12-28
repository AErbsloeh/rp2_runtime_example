# Creates version.h from version.h.in with a hash of the C sources of the firmware project.
# Comments are removed with the preprocessor of the compiler and whitespace is normalized, so changes of
# comments and formatting between tokens do not change the hash. Only changes of the code do.
#
# Usage: cmake -DSRC_DIR=<0_firmware> -DC_COMPILER=<compiler> -DPROGRAM_VERSION=<x.y>
#              -DTEMPLATE=<version.h.in> -DOUTPUT=<version.h> -P version_hash.cmake
#        cmake -DPRINT_ONLY=ON -DOUTPUT=<version.h> -P version_hash.cmake  (prints version and hash of version.h)

if(PRINT_ONLY)
    file(STRINGS ${OUTPUT} VERSION_LINES REGEX "#define PROGRAM_(VERSION|HASH_STR) ")
    string(REGEX MATCH "PROGRAM_VERSION \"([^\"]*)\"" _ "${VERSION_LINES}")
    set(PRINT_VERSION "${CMAKE_MATCH_1}")
    string(REGEX MATCH "PROGRAM_HASH_STR \"([0-9a-fA-F]+)\"" _ "${VERSION_LINES}")
    message(STATUS "Firmware ${PRINT_VERSION}, hash of the C sources: ${CMAKE_MATCH_1}")
    return()
endif()

foreach(var SRC_DIR C_COMPILER PROGRAM_VERSION TEMPLATE OUTPUT)
    if(NOT DEFINED ${var})
        message(FATAL_ERROR "version_hash.cmake: ${var} is not defined")
    endif()
endforeach()

if(NOT PROGRAM_VERSION MATCHES "^([0-9]+)\\.([0-9]+)")
    message(FATAL_ERROR "version_hash.cmake: ${PROGRAM_VERSION} is not a version like 1.2.0")
endif()
set(PROGRAM_VERSION_MAJOR ${CMAKE_MATCH_1})
set(PROGRAM_VERSION_MINOR ${CMAKE_MATCH_2})

file(GLOB_RECURSE SOURCE_FILES RELATIVE ${SRC_DIR} ${SRC_DIR}/*.c ${SRC_DIR}/*.h ${SRC_DIR}/*.pio)
list(FILTER SOURCE_FILES EXCLUDE REGEX "(^|/)build[^/]*/")
list(SORT SOURCE_FILES)

set(HASH_INPUT "")
foreach(rel ${SOURCE_FILES})
    if(rel MATCHES "\\.pio$")
        file(READ ${SRC_DIR}/${rel} content)
        string(REGEX REPLACE ";[^\n]*" "" content "${content}")
    else()
        execute_process(
            COMMAND ${C_COMPILER} -x c -fpreprocessed -dD -E -P ${SRC_DIR}/${rel}
            OUTPUT_VARIABLE content
            ERROR_VARIABLE error_text
            RESULT_VARIABLE result
        )
        if(NOT result EQUAL 0)
            message(FATAL_ERROR "version_hash.cmake: removing comments of ${rel} failed: ${error_text}")
        endif()
    endif()
    string(REGEX REPLACE "[ \t\r\n]+" " " content "${content}")
    string(APPEND HASH_INPUT "${rel}\n${content}\n")
endforeach()

string(SHA256 HASH_FULL "${HASH_INPUT}")
string(SUBSTRING ${HASH_FULL} 0 8 PROGRAM_HASH)

message(STATUS "Firmware ${PROGRAM_VERSION}, hash of the C sources: ${PROGRAM_HASH}")

# configure_file only writes the output if its content changes, so only the files which include version.h are rebuilt
configure_file(${TEMPLATE} ${OUTPUT} @ONLY)
