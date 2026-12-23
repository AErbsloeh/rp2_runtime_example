#include <stdlib.h>
#include <string.h>
#include "callbacks/rpc_callbacks.h"
#include "hardware_io.h"
#include "pico/unique_id.h"
#include "version.h"
#include "hal/daq/processing.h"
#include "hal/transport/transport.h"


// ========================== PROCOTOL FUNCS ==========================
void echo(char* buffer, size_t length){
    transport_write(buffer, length);
}


void system_reset(void){
    reset_pico_mcu(true);
}


void get_charac_system(void){
    uint64_t runtime = get_runtime_us();
    uint16_t temp_raw = rp2_adc_read_raw(&adc_temp);
    uint16_t clk_val = (uint16_t)(clock_get_hz(clk_sys) / 10000);

    char buffer_send[33] = {GET_SYSTEM_STATE};
    buffer_send[1] = (uint8_t)(get_system_state() >> 0);
    buffer_send[2] = (uint8_t)(get_system_state() >> 8);
    buffer_send[3] = (uint8_t)(clk_val >> 0);
    buffer_send[4] = (uint8_t)(clk_val >> 8);
    /* PIN STATE for byte 5 & 6 */
    buffer_send[5] = (uint8_t)((get_state_default_led() << 0x00));
    buffer_send[6] = 0x00;
    buffer_send[7] = (uint8_t)(temp_raw >> 0);
    buffer_send[8] = (uint8_t)(temp_raw >> 8);
    buffer_send[9] = PROGRAM_VERSION[0]-48;
    buffer_send[10] = PROGRAM_VERSION[2]-48;
    /* Hash of the C sources without comments (version.h) for byte 11 to 14 */
    uint32_t hash = PROGRAM_HASH;
    for(uint8_t idx = 0; idx < 4; idx++){
        buffer_send[idx+11] = (uint8_t)hash;
        hash >>= 8;
    }
    pico_unique_board_id_t board_id;
    pico_get_unique_board_id(&board_id);
    for(uint8_t idx = 0; idx < 8; idx++){
        buffer_send[idx+15] = board_id.id[idx];
    }
    /* Runtime for byte 23 to 30 */
    for(uint8_t idx = 0; idx < 8; idx++){
        buffer_send[idx+23] = (uint8_t)runtime;
        runtime >>= 8;
    }
    /* Last error code (error_code_t) for byte 31 and 32 */
    buffer_send[31] = (uint8_t)(system_error_code >> 0);
    buffer_send[32] = (uint8_t)(system_error_code >> 8);
    transport_write(buffer_send, sizeof(buffer_send));
}


void get_number_daq(void){
    char buffer_send[2] = {GET_NUMBER_DAQ};
    buffer_send[1] = daq_num_streams;
    transport_write(buffer_send, sizeof(buffer_send));   
}


void get_charac_daq(char* buffer, size_t length){
    char buffer_send[21] = {GET_CHARAC_DAQ};
    uint8_t sel_stream = (uint8_t)buffer[length-1];
    if(sel_stream >= daq_num_streams){
        transport_write(buffer_send, sizeof(buffer_send));
        return;
    }
    daq_data_t* data = daq_streams[sel_stream];
    tmr_repeat_irq_t* timer = daq_stream_timers[sel_stream];

    uint16_t num_bytes_sample = daq_get_number_bytes_per_sample(data);
    uint16_t num_bytes_batch = daq_get_number_bytes_per_batch(data);
    uint16_t num_bytes = (data->send_mode) ? num_bytes_batch : num_bytes_sample;
    uint16_t num_samples = (data->send_mode) ? data->num_samples : 1;
    uint64_t runtime = -timer->period_us;

    buffer_send[1] = (uint8_t)(data->packet_id);
    buffer_send[2] = (uint8_t)(data->packet_tail);
    buffer_send[3] = (uint8_t)(data->is_signed);
    buffer_send[4] = (uint8_t)(data->send_mode);
    buffer_send[5] = (uint8_t)(data->num_channels >> 0);
    buffer_send[6] = (uint8_t)(data->num_channels >> 8);
    buffer_send[7] = (uint8_t)(num_samples >> 0);
    buffer_send[8] = (uint8_t)(num_samples >> 8);
    buffer_send[9] = (uint8_t)(num_bytes >> 0);
    buffer_send[10] = (uint8_t)(num_bytes >> 8);
    buffer_send[11] = (uint8_t)(data->element_size);
    buffer_send[12] = (uint8_t)(data->data_type);
    for(uint8_t idx = 0; idx < 8; idx++){
        buffer_send[13+idx] = (uint8_t)runtime;
        runtime >>= 8;
    }
    transport_write(buffer_send, sizeof(buffer_send));   
}


void enable_led(void){
    set_state_default_led(true);
}


void disable_led(void){
    set_state_default_led(false);
}


void toggle_led(void){
    toggle_state_default_led();
}


void start_daq(void){
    daq_start_sampling(&tmr_daq0_hndl);
    set_system_state(STATE_DAQ);
    irq_tmr_system(NULL);   // first packet of the system stream right at the start, then every second
    daq_start_sampling(&tmr_system_hndl);
}


void stop_daq(void){
    set_system_state(STATE_IDLE);
    daq_stop_sampling(&tmr_daq0_hndl);
    daq_stop_sampling(&tmr_system_hndl);
}


void update_period_daq(char* buffer, size_t length){
    float new_sampling_rate_hz = (buffer[length-2] << 8) | (buffer[length-1] << 0);
    if(new_sampling_rate_hz < 1.0f){
        return;
    }
    int64_t new_rate_us = (float)-1000000 / new_sampling_rate_hz;
    daq_update_sampling_rate(&tmr_daq0_hndl, new_rate_us);
}


static uint8_t *apply_block = NULL;
static size_t apply_block_size = 0;


static bool apply_block_prepare(const processing_config_t *config){
    if(config == NULL){
        return false;
    }
    if(apply_block == NULL){
        apply_block_size = processing_get_num_bytes(&config->in);
        apply_block = calloc(apply_block_size, sizeof(uint8_t));
    }
    return (apply_block != NULL);
}


/*! \brief RPC APPLY_DATA: writes the content of one frame into the staging block of the input of the processing
    The first byte of the data is the counter (index of the frame), the other bytes are the content of the block at this index.
    So a lost frame leaves only its own bytes at 0 and the other bytes stay at their position. Bytes behind the end of the block are dropped
    \param buffer     Pointer to the received frame (command and data, first byte of the transmission at the highest index)
    \param length     Number of bytes of the frame
*/
void apply_data(char* buffer, size_t length){
    const processing_config_t *config = processing_get_config();
    if((length < 3) || !apply_block_prepare(config)){
        return;
    }
    const size_t num_payload = length - 2;
    const size_t offset = (size_t)((uint8_t)buffer[length - 1]) * num_payload;
    for(size_t idx = 0; idx < num_payload; idx++){
        if((offset + idx) < apply_block_size){
            apply_block[offset + idx] = (uint8_t)buffer[length - 2 - idx];
        }
    }
}


/*! \brief RPC PROCESS_DATA: hands the staging block over to core 1 and sets it back to 0, so bytes which were not applied are 0 */
void process_data(void){
    const processing_config_t *config = processing_get_config();
    if(!apply_block_prepare(config)){
        return;
    }
    processing_submit(PROCESSING_SOURCE_HOST, apply_block);
    memset(apply_block, 0, apply_block_size);
}


/*! \brief RPC GET_CHARAC_PROCESSING: sends the layout of the input and output block (channels, samples, element size) */
void get_charac_processing(void){
    const processing_config_t *config = processing_get_config();
    char buffer_send[11] = {GET_CHARAC_PROCESSING};
    if(config != NULL){
        buffer_send[1] = (uint8_t)(config->in.num_channels >> 0);
        buffer_send[2] = (uint8_t)(config->in.num_channels >> 8);
        buffer_send[3] = (uint8_t)(config->in.num_samples >> 0);
        buffer_send[4] = (uint8_t)(config->in.num_samples >> 8);
        buffer_send[5] = (uint8_t)(config->in.element_size);
        buffer_send[6] = (uint8_t)(config->out.num_channels >> 0);
        buffer_send[7] = (uint8_t)(config->out.num_channels >> 8);
        buffer_send[8] = (uint8_t)(config->out.num_samples >> 0);
        buffer_send[9] = (uint8_t)(config->out.num_samples >> 8);
        buffer_send[10] = (uint8_t)(config->out.element_size);
    }
    transport_write(buffer_send, sizeof(buffer_send));
}


// ======================== CALLABLE FUNCS ==========================
bool apply_rpc_callback(transport_rx_buffer_t *data){    
    bool valid_state = true;
    if((data->ready) && (data->data[0] < USB_CMD_COUNT)){
        char *buffer = data->data;
        switch(buffer[0]){
            case ECHO:                  echo(buffer, data->length);                 break;
            case RESET:                 system_reset();                             break;
            case GET_SYSTEM_STATE:      get_charac_system();                        break;
            case GET_NUMBER_DAQ:        get_number_daq();                           break;
            case GET_CHARAC_DAQ:        get_charac_daq(buffer, data->length);       break;   
            case ENABLE_LED:            enable_led();                               break;
            case DISABLE_LED:           disable_led();                              break;
            case TOGGLE_LED:            toggle_led();                               break;
            case START_DAQ:             start_daq();                                break;
            case STOP_DAQ:              stop_daq();                                 break;
            case SET_PERIOD_DAQ:        update_period_daq(buffer, data->length);    break;
            case PROCESS_DATA:          process_data();                             break;
            case APPLY_DATA:            apply_data(buffer, data->length);           break;
            case GET_CHARAC_PROCESSING: get_charac_processing();                    break;
            default:                    valid_state = false;                        break;        
        }  
        data->ready = false;
    }
    return valid_state;
}
      