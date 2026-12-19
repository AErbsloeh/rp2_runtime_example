#ifndef TRANSPORT_ETH_CONFIG_H_
#define TRANSPORT_ETH_CONFIG_H_

// Configuration of the Ethernet transport with the W5500 (TRANSPORT_BACKEND eth_tcp or eth_udp)
// Values for the KB2040 with WIZ850io on SPI0. The host computer has to be in the same subnet
// (e.g. 192.168.1.10 / 255.255.255.0). API: transport="tcp" or "udp", host=TRANSPORT_ETH_IP, port=TRANSPORT_ETH_PORT
#include "hardware/spi.h"

// ---- SPI and control lines
#define TRANSPORT_ETH_SPI           spi0
#define TRANSPORT_ETH_PIN_SCK       2
#define TRANSPORT_ETH_PIN_MOSI      3
#define TRANSPORT_ETH_PIN_MISO      4
#define TRANSPORT_ETH_PIN_CSN       9
#define TRANSPORT_ETH_PIN_RSTN      8       // W5500_GPIO_UNUSED (255): software reset
#define TRANSPORT_ETH_PIN_INTN      7       // W5500_GPIO_UNUSED (255): polling over SPI
#define TRANSPORT_ETH_SPI_KHZ       31250   // RP2040: 125 MHz / even divider, e.g. 31250, 20833, 15625

// ---- Network
// DHCP: IP address, subnet mask and gateway come from the router. The Pico prints its address on the USB console,
// the router shows it under TRANSPORT_ETH_HOSTNAME (a reservation in the router keeps it fixed). Without an answer
// within 6 s (e.g. cable directly at the computer), the fixed values below are used and DHCP is tried in the background.
#define TRANSPORT_ETH_USE_DHCP      false
#define TRANSPORT_ETH_HOSTNAME      "rp2-runtime"
#define TRANSPORT_ETH_IP            {192, 168, 1, 50}
#define TRANSPORT_ETH_NETMASK       {255, 255, 255, 0}
#define TRANSPORT_ETH_GATEWAY       {192, 168, 1, 1}
#define TRANSPORT_ETH_PORT          4242
// MAC address: fixed value or derived from the unique ID of the board (each board has its own, stays the same)
#define TRANSPORT_ETH_MAC_FROM_BOARD_ID false
#define TRANSPORT_ETH_MAC           {0x02, 0x00, 0x00, 0x00, 0x55, 0x00}

// ---- Buffers
#define TRANSPORT_ETH_PACKET_SIZE   16384   // Buffer of the W5500 per direction (1024 ... 16384, with DHCP at most 8192)
#define TRANSPORT_ETH_RX_QUEUE_SIZE 2048    // Received bytes, which wait for processing (UDP: larger than 1472)
#define TRANSPORT_ETH_USB_WAIT_MS   8000    // Waiting time for the USB console at the start (0: no waiting)

#endif
