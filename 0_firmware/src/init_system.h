#ifndef INIT_SYSTEM_H_
#define INIT_SYSTEM_H_


#include "pico/stdlib.h"
#include "stdbool.h"

/*! \brief Enum struct for defining suitable system states
*/
typedef enum{
    STATE_ERROR = 0,
    STATE_RESET,
    STATE_INIT,
    STATE_IDLE,
    STATE_TEST,
    STATE_DAQ,
    STATE_FLASH,
    STATE_ERASE_FLASH,
} system_state_t;


/*! \brief Enum struct for defining suitable error codes (last error of the system, sent with the system state)
*   The order has to match the list of names in the Python API (BasicAPI._error_names). Own codes of a project are added
*   behind COM_FAILED (before ERROR_COUNT); the Python API gets their names with extend_errors_list()
*/
typedef enum {
    NOTHING = 0,
    DO_RESET,
    INIT_ADC_FAILED,
    INIT_DAQ_FAILED,
    INIT_PROCESSING_FAILED,
    COM_FAILED,
    ERROR_COUNT     // Just for getting the number of error codes, not an actual error
} error_code_t;


/*! \brief Function for resetting the Pico MCU
* \param wait_until_done    Boolean for waiting routine until reset is done
*/
void reset_pico_mcu(bool wait_until_done);


/*! \brief  Function for initialisating the GPIO and modules of RP Pico (used in this system)
*   \param block_com    Boolean for waiting routine until communication port is opened
*   \return             Boolean for initialisation of RPi Pico device completed
*/
bool init_gpio_pico(bool block_com);


/*! \brief  Function for initialisating the System Functionalities
    \return             Boolean for done initialisation of system
*/
bool init_system(void);


/*! \brief Function for getting the status register of the system
*/
system_state_t get_system_state(void);


/*! \brief Function for getting the status register of the system
* \param state      New state to set
* \return           Boolean if new state is valid
*/
bool set_system_state(system_state_t state);


#endif
