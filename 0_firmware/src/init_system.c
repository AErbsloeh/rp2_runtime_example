#include "src/init_system.h"
#include "hal/daq/processing.h"
#include "hal/transport/transport.h"
#include "hardware/watchdog.h"
#include "hardware_io.h"
#include "callbacks/gpio_callbacks.h"


void reset_pico_mcu(bool wait_until_done){
    system_error_code = DO_RESET;
    set_system_state(STATE_RESET);
    watchdog_enable(100, 1);
    if(wait_until_done){
        while(true){
            tight_loop_contents();
        }
    };
}


bool init_gpio_pico(bool block_com){
    system_error_code = NOTHING;

    // --- Init of transport before CYW43 LED usage on Pico W boards
    transport_init(&rx_buffer);
    if (block_com) {
        transport_wait_until_connected();
    }

    // --- Init of GPIOs
    //set_gpio_default_led(LED_PIN_DEFAULT); // Activate only for custom boards (KB2040 -> WS2812, PICO1/2_W -> CYW43)
    set_system_state(STATE_INIT);
    init_default_led();
    set_state_default_led(false);

    // --- Init GPIO + IRQ (Low Level)
    /*gpio_init(BUTTON_BOARD);
    gpio_set_dir(BUTTON_BOARD, GPIO_IN);
    gpio_pull_up(BUTTON_BOARD);
    gpio_set_slew_rate(BUTTON_BOARD, GPIO_SLEW_RATE_SLOW);
    gpio_set_irq_enabled_with_callback(BUTTON_BOARD, GPIO_IRQ_EDGE_FALL, true, &irq_gpio_callbacks);*/

    sleep_ms(1);
    return true;
}


bool init_system(void){
    #define NUMBER_INIT_DEVICES 3
    uint8_t num_init_done = 0;
	
	// --- Internal ADC
	if(rp2_adc_init(&adc_temp))
		num_init_done++;
    else
        system_error_code = INIT_ADC_FAILED;

    // --- DAQ streams (each with the timer of daq_stream_timers, counted as one device)
    bool daq_init_ok = true;
    for(uint8_t idx = 0; idx < daq_num_streams; idx++){
        daq_init_ok &= daq_init_sampling(daq_stream_timers[idx], daq_streams[idx]);
    }
    if(daq_init_ok)
        num_init_done++;
    else
        system_error_code = INIT_DAQ_FAILED;

    // --- Enabling the data processor on core 1
    if(processing_init(&processing_config)){
        if(processing_start())
            num_init_done++;
        else
            system_error_code = INIT_PROCESSING_FAILED;
    } else {
        system_error_code = INIT_PROCESSING_FAILED;
    }

    // --- Blocking Routine if init is not completed
    sleep_ms(1);
    if(num_init_done == NUMBER_INIT_DEVICES){
        set_system_state(STATE_IDLE);
        return true;
    } else {
        set_system_state(STATE_ERROR);
        return false;
    }
}


system_state_t get_system_state(void){
    return system_state;
}


bool set_system_state(system_state_t new_state){
    bool valid_state = false;
    
    if((system_state != new_state)){
        system_state = new_state;
        switch(new_state){
            case STATE_ERROR:
                set_state_default_led(true);
                valid_state = false;
                break;
            case STATE_INIT:
                set_state_default_led(false);
                valid_state = true;
                break;
            case STATE_IDLE:
                set_state_default_led(true);
                valid_state = true;
                break;
            case STATE_TEST:
                set_state_default_led(true);
                valid_state = true;
                break;
            case STATE_DAQ:
                set_state_default_led(false);
                valid_state = true;
                break;
            case STATE_FLASH:
                set_state_default_led(false);
                valid_state = true;
                break;     
            case STATE_ERASE_FLASH:
                set_state_default_led(false);
                valid_state = true;
                break;            
            default:
                set_state_default_led(false);
                valid_state = false;
                break;
        }
        return valid_state;
    } else {
        return false;
    };    
}
