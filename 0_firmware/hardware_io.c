#include "hardware_io.h"
#include "stdlib.h"


system_state_t system_state = STATE_ERROR;
error_code_t system_error_code = NOTHING;
// ==================== I2C DEFINITION =====================
/*i2c_rp2_t i2c_mod = {
	.pin_sda = PICO_DEFAULT_I2C_SDA_PIN,
	.pin_scl = PICO_DEFAULT_I2C_SCL_PIN,
	.i2c_mod = i2c0,
	.fi2c_khz = 100,
	.avai_devices = 0,
	.init_done = false	
};*/


// ==================== SPI DEFINITION =====================
/*spi_rp2_t spi_mod = {
	.pin_mosi = PICO_DEFAULT_SPI_TX_PIN,
    .pin_sclk = PICO_DEFAULT_SPI_SCK_PIN,
    .pin_miso = PICO_DEFAULT_SPI_RX_PIN,
    .spi_mod = PICO_DEFAULT_SPI,
    .fspi_khz = 1000,
    .mode = 0,
    .msb_first = true,
    .init_done = false
};*/

// --- FPGA flash and FPGA logic on one shared SPI bus (values of the elasticAI.env5, please adapt pins to your board)
/*spi_rp2_t spi_fpga = {
    .pin_mosi = 3,
    .pin_sclk = 2,
    .pin_miso = 0,
    .spi_mod = spi0,
    .fspi_khz = 48000,
    .mode = 0,
    .msb_first = true,
    .init_done = false
};

fpga_flash_t flash_custom = {
    .spi = &spi_fpga,
    .gpio_csn = 1,
    .gpio_progb = 12,
    .gpio_initb = 255,
    .use_initb = false,
    .gpio_done = 255,
    .use_done = false,
    .use_32bit = false,
    .page_size = 256,
    .block_size = 4096 * 8
};

fpga_logic_t fpga_custom = {
    .spi = &spi_fpga,
    .gpio_csn = 5,
    .gpio_rstn = 6,
    .gpio_rdy = 7,
    .init_done = false
};

fpga_spi_shared_t fpga_bus = {
    .flash = &flash_custom,
    .logic = &fpga_custom,
    .fspi_khz_flash = 48000,
    .fspi_khz_logic = 1000,
    .attached = false
};*/


// =============== PICO/SYSTEM DEFINITION ==================
// --- Internal Temp Sensor
rp2_adc_t adc_temp = {
    .adc_channel = RP2_ADC_TEMP,
    .sampling_rate = 1,
    .buffersize = 1,
    .use_dma = false,
    .init_done = false
};

// --- USB PROTOCOL
transport_rx_buffer_t rx_buffer = {
	.ready = false,
	.length = NUM_BYTES_COM_DATA + 1,
	.position = NUM_BYTES_COM_DATA,
    .data = NULL
};  

// =============== Registry of all DAQ streams (order = index used by GET_CHARAC_DAQ) ===============
// --- DAQ Sampling Processes
daq_data_t daq_config0 = {
    .packet_id = 0xA0,
    .packet_tail = 0xFF,
    .iteration = 0,
    .runtime_first = 0,
    .runtime_last = 0,
    .is_signed = false,
    .element_size = sizeof(uint16_t),
    .data_type = DAQ_TYPE_SAMPLE,
    .num_channels = 2,
    .num_samples = 1,
    .send_mode = DAQ_MODE_SAMPLE,
    .new_data = false
};

daq_data_t daq_config1 = {
    .packet_id = 0xFA,
    .packet_tail = 0xBC,
    .iteration = 0,
    .runtime_first = 0,
    .runtime_last = 0,
    .is_signed = false,
    .element_size = sizeof(uint16_t),
    .data_type = DAQ_TYPE_SAMPLE,
    .num_channels = 1,
    .num_samples = 64,
    .send_mode = DAQ_MODE_BUFFER,
    .new_data = false
};

#ifndef DAQ_TYPE_SYSTEM
    #define DAQ_TYPE_SYSTEM 0x06    // for a rp2_runtime_library without the system stream type
#endif
/* System state as own DAQ stream (state, clock in 10 kHz, pins, raw value of the temperature sensor), sent with its own
   timer (tmr_system_hndl) while the DAQ runs. So the host gets the state as packet with CRC between the other DAQ packets
   (GET_SYSTEM_STATE would mix its answer into the DAQ packets) */
daq_data_t daq_config_system = {
    .packet_id = 0xC0,
    .packet_tail = 0xC1,
    .iteration = 0,
    .runtime_first = 0,
    .runtime_last = 0,
    .is_signed = false,
    .element_size = sizeof(uint16_t),
    .data_type = DAQ_TYPE_SYSTEM,
    .num_channels = 4,
    .num_samples = 1,
    .send_mode = DAQ_MODE_SAMPLE,
    .new_data = false
};

daq_data_t* const daq_streams[] = {&daq_config0, &daq_config1, &daq_config_system};
// Timer of each stream (same order as daq_streams), used for the sampling period in GET_CHARAC_DAQ
tmr_repeat_irq_t* const daq_stream_timers[] = {&tmr_daq0_hndl, &tmr_daq0_hndl, &tmr_system_hndl};
const uint8_t daq_num_streams = sizeof(daq_streams) / sizeof(daq_streams[0]);

/*! \brief IRQ routine of the DAQ timer: reads the sensors, writes the raw data into daq_config0 and hands all channels over to the processing on core 1 (run_sequential selects the data)
    \param rt     Pointer to the repeating timer
    \return       true to keep the timer running
*/
uint16_t data_raw0[2] = {0, 0};
bool irq_tmr_daq0(repeating_timer_t *rt){
    data_raw0[0] += 16;
    data_raw0[1] = rp2_adc_read_raw(&adc_temp);

    daq_irq_process(&daq_config0, data_raw0);

    processing_push_sample((const uint8_t*)data_raw0, sizeof(data_raw0));
    return true;
};
repeating_timer_t tmr_daq0;
tmr_repeat_irq_t tmr_daq0_hndl = {
    .timer = &tmr_daq0,
    .irq_number = 0,
    .period_us = -250000,
    .alarm_done = false,
    .enable_state = false,
    .init_done = false,
    .func_irq = irq_tmr_daq0
};

/*! \brief IRQ routine of the system timer: writes the system state into daq_config_system (also called once at the start of the DAQ)
    \param rt     Pointer to the repeating timer (not used, can be NULL)
    \return       true to keep the timer running
*/
uint16_t data_system[4] = {0, 0, 0, 0};
bool irq_tmr_system(repeating_timer_t *rt){
    (void)rt;
    data_system[0] = (uint16_t)get_system_state();
    data_system[1] = (uint16_t)(clock_get_hz(clk_sys) / 10000);
    data_system[2] = (uint16_t)(get_state_default_led() << 0);
    data_system[3] = rp2_adc_read_raw(&adc_temp);
    daq_irq_process(&daq_config_system, data_system);
    return true;
};
repeating_timer_t tmr_system;
tmr_repeat_irq_t tmr_system_hndl = {
    .timer = &tmr_system,
    .irq_number = 1,
    .period_us = -1000000,
    .alarm_done = false,
    .enable_state = false,
    .init_done = false,
    .func_irq = irq_tmr_system
};


// ================= DATA PROCESSING (CORE 1) ==============
const processing_config_t processing_config = {
    .in = {
        .num_channels = 2,
        .num_samples = 1,
        .element_size = sizeof(uint16_t)
    },
    .out = {
        .num_channels = 1,
        .num_samples = 1,
        .element_size = sizeof(uint16_t)
    },
    .queue_depth = 8,
    .daq_out = &daq_config1,
    .func = run_sequential
};
