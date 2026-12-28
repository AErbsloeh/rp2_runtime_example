# Generated Cmake Pico project file

cmake_minimum_required(VERSION 3.13)

set(CMAKE_C_STANDARD 11)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# Initialise pico_sdk from installed location
# (note this can come from environment, CMake cache etc)

# == DO NOT EDIT THE FOLLOWING LINES for the Raspberry Pi Pico VS Code Extension to work ==
if(WIN32)
    set(USERHOME $ENV{USERPROFILE})
else()
    set(USERHOME $ENV{HOME})
endif()
set(sdkVersion 2.1.1)
set(toolchainVersion 14_2_Rel1)
set(picotoolVersion 2.1.1)
set(picoVscode ${USERHOME}/.pico-sdk/cmake/pico-vscode.cmake)
if (EXISTS ${picoVscode})
    include(${picoVscode})
endif()
# ===================================================================================
set(PICO_BOARD pico2 CACHE STRING "Board type")
option(USE_LOCAL_RUNTIME_LIBRARY "Use local rp2_runtime_library" OFF)

# set the transport backend (either usb, wifi, bt, eth_tcp or eth_udp, only one radio backend per firmware)
# eth_tcp / eth_udp: Ethernet with the W5500, configuration in transport_eth_config.h
set(TRANSPORT_BACKEND "usb" CACHE STRING "Transport backend")
set_property(CACHE TRANSPORT_BACKEND PROPERTY STRINGS usb wifi bt eth_tcp eth_udp)

# Pull in Raspberry Pi Pico SDK (must be before project)
include(pico_sdk_import.cmake)
project(main C CXX ASM)

# Initialise the Raspberry Pi Pico SDK
pico_sdk_init()

# Version of the last Git tag (e.g. v1.2.0), read while configuring. Without Git or a tag it is 0.0.0
set(PROGRAM_VERSION "0.0.0")
find_package(Git QUIET)
if(GIT_FOUND)
    execute_process(
        COMMAND ${GIT_EXECUTABLE} describe --tags --match "v[0-9]*.[0-9]*"
        WORKING_DIRECTORY ${CMAKE_CURRENT_LIST_DIR}
        OUTPUT_VARIABLE GIT_VERSION
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(GIT_VERSION MATCHES "^v([0-9]+\\.[0-9]+.*)$")
        set(PROGRAM_VERSION "${CMAKE_MATCH_1}")
    endif()
endif()

# Add executable. Default name is the project name
add_executable(main 
    main.c 
    callbacks/gpio_callbacks.c
    callbacks/rpc_callbacks.c
    src/init_system.c
    src/user_logic.c
    hardware_io.c
)

pico_set_program_name(main "main")
pico_set_program_version(main "${PROGRAM_VERSION}")

# version.h with the version and the hash of the C sources (without comments): created while configuring (for the IDE)
# and by the target version_hash with each build, so the hash always matches the code
set(VERSION_HASH_COMMAND ${CMAKE_COMMAND}
    -DSRC_DIR=${CMAKE_CURRENT_LIST_DIR}
    -DC_COMPILER=${CMAKE_C_COMPILER}
    -DPROGRAM_VERSION=${PROGRAM_VERSION}
    -DTEMPLATE=${CMAKE_CURRENT_LIST_DIR}/version.h.in
    -DOUTPUT=${CMAKE_BINARY_DIR}/version.h
    -P ${CMAKE_CURRENT_LIST_DIR}/cmake/version_hash.cmake
)
execute_process(COMMAND ${VERSION_HASH_COMMAND} RESULT_VARIABLE VERSION_HASH_RESULT)
if(NOT VERSION_HASH_RESULT EQUAL 0)
    message(FATAL_ERROR "Creating version.h failed")
endif()
add_custom_target(version_hash
    COMMAND ${VERSION_HASH_COMMAND}
    BYPRODUCTS ${CMAKE_BINARY_DIR}/version.h
    COMMENT "Creating version.h with the hash of the C sources"
    VERBATIM
)
add_dependencies(main version_hash)
target_include_directories(main PRIVATE ${CMAKE_BINARY_DIR})

if(TRANSPORT_BACKEND STREQUAL "wifi")
    set(PICO_WIFI_TCP_ENABLED ON CACHE BOOL "Enable Wifi TCP HAL library" FORCE)
else()
    set(PICO_WIFI_TCP_ENABLED OFF CACHE BOOL "Disable Wifi TCP HAL library" FORCE)
endif()

if(TRANSPORT_BACKEND STREQUAL "bt")
    set(PICO_BTSTACK_ENABLED ON CACHE BOOL "Enable Bluetooth SPP HAL library" FORCE)
else()
    set(PICO_BTSTACK_ENABLED OFF CACHE BOOL "Disable Bluetooth SPP HAL library" FORCE)
endif()

if(USE_LOCAL_RUNTIME_LIBRARY)
    add_subdirectory(
        ${CMAKE_CURRENT_LIST_DIR}/../../rp2_runtime_library
        ${CMAKE_BINARY_DIR}/rp2_runtime_library
    )
else()
    include(FetchContent)
    FetchContent_Declare(
        custom_library
        GIT_REPOSITORY https://github.com/AErbsloeh/rp2_runtime_library.git
        GIT_TAG        main
    )
    FetchContent_MakeAvailable(custom_library)
endif()

# --- Define Transport Backend
if(TRANSPORT_BACKEND STREQUAL "usb")
    target_link_libraries(main hal_transport_usb)
elseif(TRANSPORT_BACKEND STREQUAL "wifi")
    target_link_libraries(main hal_transport_wifi)
elseif(TRANSPORT_BACKEND STREQUAL "bt")
    target_link_libraries(main hal_transport_bt)
elseif(TRANSPORT_BACKEND STREQUAL "eth_tcp")
    target_link_libraries(main hal_transport_eth_tcp)
elseif(TRANSPORT_BACKEND STREQUAL "eth_udp")
    target_link_libraries(main hal_transport_eth_udp)
else()
    message(FATAL_ERROR "Unsupported TRANSPORT_BACKEND: ${TRANSPORT_BACKEND}")
endif()


# Modify the below lines to enable/disable output over UART/USB
pico_enable_stdio_uart(main false)
pico_enable_stdio_usb(main true)

# Add the standard library to the build
target_link_libraries(main
    pico_stdlib
    pico_bootsel_via_double_reset
    pico_multicore
    pico_unique_id
    hardware_watchdog
    hardware_clocks
    hardware_gpio
    # ---- Include Hardware Abstraction Layer (HAL) libraries
    hal_helper
	hal_adc
    #hal_btspp
    hal_clk
    hal_daq
    hal_i2c
    hal_led
    #hal_osc
    #hal_pwm
    #hal_pwr_single
    #hal_pwr_dual
    hal_spi
    hal_tmr
    #hal_uart
    #hal_wifi_tcp
    #hal_wifi_udp
     # ---- Include ADC libraries
    #adc_ad4858
    #adc_ad7779
    #adc_ads8881
    # ---- Include DAC libraries
    #dac_ad57x4
    #dac_ad5765
    #dac_ltc2668
    # ---- Include peripherie libraries
    #peri_sd
    #peri_ws2812
    #peri_oled4440
    #peri_w5500
    #peri_fpga_flash
    #peri_fpga_logic
    # ---- Include digital potentiometer libraries
    #poti_ad526x   
    #poti_ad528x
    #poti_ad5141_i2c
    #poti_ad5141_spi
    #poti_ad5142a
    # ---- Include sensor libraries
    #sens_adxl345_i2c
    sens_bme680_i2c
    #sens_bmi270_i2c
    #sens_pac193x
    #sens_sht21
    #sens_veml7700
    #sens_vl6180
)
get_target_property(LINK_LIBS main LINK_LIBRARIES)

# Define definition and set flags if used (necessary for external file handling)
if(PICO_BOARD MATCHES "_w" AND NOT (TRANSPORT_BACKEND STREQUAL "wifi" OR TRANSPORT_BACKEND STREQUAL "bt"))
    target_compile_definitions(main PUBLIC ADD_CYW43_SUPPORT)
endif()

if(TRANSPORT_BACKEND STREQUAL "bt" OR "hal_btspp" IN_LIST LINK_LIBS OR "hal_transport_bt" IN_LIST LINK_LIBS)
    set(PICO_BTSTACK_ENABLED ON CACHE BOOL "Enable Bluetooth SPP HAL library" FORCE)
else()
    set(PICO_BTSTACK_ENABLED OFF CACHE BOOL "Disable Bluetooth SPP HAL library" FORCE)
endif()

if(("peri_fpga_logic" IN_LIST LINK_LIBS) OR ("peri_fpga_flash" IN_LIST LINK_LIBS))
    target_compile_definitions(main PRIVATE ADD_FPGA_SUPPORT)
    target_sources(main PRIVATE callbacks/fpga_callbacks.c)
endif()

if(TRANSPORT_BACKEND STREQUAL "wifi" OR "hal_wifi_tcp" IN_LIST LINK_LIBS OR "hal_transport_wifi" IN_LIST LINK_LIBS)
    set(PICO_WIFI_TCP_ENABLED ON CACHE BOOL "Enable Wifi TCP HAL library" FORCE)
else()
    set(PICO_WIFI_TCP_ENABLED OFF CACHE BOOL "Disable Wifi TCP HAL library" FORCE)
endif()

if("peri_sd" IN_LIST LINK_LIBS)
    set(PICO_SD_ENABLED ON CACHE BOOL "Enable SD card library" FORCE)
else()
    set(PICO_SD_ENABLED OFF CACHE BOOL "Disable SD card library" FORCE)
endif()

# Add the standard include files to the build
target_include_directories(main PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}
)
pico_add_extra_outputs(main)
# Version and hash of the C sources at the end of the build output (from version.h of this build)
add_custom_command(TARGET main POST_BUILD
    COMMAND ${CMAKE_COMMAND} -DPRINT_ONLY=ON -DOUTPUT=${CMAKE_BINARY_DIR}/version.h
            -P ${CMAKE_CURRENT_LIST_DIR}/cmake/version_hash.cmake
    VERBATIM
)
