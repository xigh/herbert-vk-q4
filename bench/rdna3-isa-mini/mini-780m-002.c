#include <hsa/hsa.h>
#include <inttypes.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

// Affiche l’appel HSA en échec et le diagnostic du runtime.
#define CHECK(call) do { \
    hsa_status_t status = (call); \
    if (status != HSA_STATUS_SUCCESS) { \
        const char *description = "unknown error"; \
        hsa_status_string(status, &description); \
        fprintf(stderr, "%s: %s\n", #call, description); \
        exit(EXIT_FAILURE); \
    } \
} while (0)

// Le statut INFO_BREAK arrête l’itération au premier agent GPU.
static hsa_status_t find_gpu(hsa_agent_t agent, void *result)
{
    hsa_device_type_t type;
    CHECK(hsa_agent_get_info(agent, HSA_AGENT_INFO_DEVICE, &type));
    if (type != HSA_DEVICE_TYPE_GPU)
        return HSA_STATUS_SUCCESS;
    *(hsa_agent_t *)result = agent;
    return HSA_STATUS_INFO_BREAK;
}

// Cherche une région globale que HSA autorise pour les arguments du kernel.
static hsa_status_t find_kernarg(hsa_region_t region, void *result)
{
    hsa_region_segment_t segment;
    uint32_t flags;
    CHECK(hsa_region_get_info(region, HSA_REGION_INFO_SEGMENT, &segment));
    if (segment != HSA_REGION_SEGMENT_GLOBAL)
        return HSA_STATUS_SUCCESS;
    CHECK(hsa_region_get_info(region, HSA_REGION_INFO_GLOBAL_FLAGS, &flags));
    if (!(flags & HSA_REGION_GLOBAL_FLAG_KERNARG))
        return HSA_STATUS_SUCCESS;
    *(hsa_region_t *)result = region;
    return HSA_STATUS_INFO_BREAK;
}

// Les huit premiers octets contiennent le pointeur transmis au kernel.
// Le champ value, situé dans la même allocation, sert de sortie au test.
struct arguments {
    uint64_t address;
    uint32_t value[4];
};

int main(void)
{
    CHECK(hsa_init());
    hsa_agent_t gpu = {0};
    hsa_region_t region = {0};
    if (hsa_iterate_agents(find_gpu, &gpu) != HSA_STATUS_INFO_BREAK ||
        hsa_agent_iterate_regions(gpu, find_kernarg, &region) != HSA_STATUS_INFO_BREAK) {
        fputs("GPU or kernarg region unavailable\n", stderr);
        return EXIT_FAILURE;
    }

    char name[64];
    CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_NAME, name));
    printf("GPU: %s\n", name);
    if (strcmp(name, "gfx1103") != 0)
        return EXIT_FAILURE;

    // Charge et fige le binaire AMDGPU pour obtenir le descripteur du kernel.
    FILE *object = fopen("mini-780m-002.hsaco", "rb");
    if (!object) {
        perror("mini-780m-002.hsaco");
        return EXIT_FAILURE;
    }
    hsa_code_object_reader_t reader;
    hsa_executable_t executable;
    hsa_executable_symbol_t symbol;
    hsa_profile_t profile;
    CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_PROFILE, &profile));
    CHECK(hsa_code_object_reader_create_from_file(fileno(object), &reader));
    CHECK(hsa_executable_create_alt(profile, HSA_DEFAULT_FLOAT_ROUNDING_MODE_DEFAULT,
                                    NULL, &executable));
    CHECK(hsa_executable_load_agent_code_object(executable, gpu, reader, NULL, NULL));
    CHECK(hsa_executable_freeze(executable, NULL));
    CHECK(hsa_executable_get_symbol_by_name(executable, "store_marker.kd", &gpu, &symbol));

    // Récupère l’adresse du descripteur et initialise la sortie à zéro.
    uint64_t kernel;
    CHECK(hsa_executable_symbol_get_info(symbol, HSA_EXECUTABLE_SYMBOL_INFO_KERNEL_OBJECT, &kernel));
    void *allocation;
    CHECK(hsa_memory_allocate(region, sizeof(struct arguments), &allocation));
    struct arguments *args = allocation;
    args->address = (uintptr_t)&args->value;
    for (unsigned i = 0; i < 4; ++i) args->value[i] = 0;

    // Crée une file HSA à producteur unique et un signal de fin initialisé à 1.
    uint32_t queue_size;
    CHECK(hsa_agent_get_info(gpu, HSA_AGENT_INFO_QUEUE_MIN_SIZE, &queue_size));
    hsa_queue_t *queue;
    CHECK(hsa_queue_create(gpu, queue_size, HSA_QUEUE_TYPE_SINGLE, NULL, NULL, 0, 0, &queue));
    hsa_signal_t complete;
    CHECK(hsa_signal_create(1, 0, NULL, &complete));

    // Réserve un emplacement dans la file circulaire et prépare un work-item.
    uint64_t index = hsa_queue_add_write_index_relaxed(queue, 1);
    hsa_kernel_dispatch_packet_t *packet = queue->base_address;
    packet += index & (queue->size - 1);
    packet->setup = 1 << HSA_KERNEL_DISPATCH_PACKET_SETUP_DIMENSIONS;
    packet->workgroup_size_x = packet->workgroup_size_y = packet->workgroup_size_z = 1;
    packet->grid_size_x = packet->grid_size_y = packet->grid_size_z = 1;
    packet->workgroup_size_x = packet->grid_size_x = 4;
    packet->private_segment_size = packet->group_segment_size = 0;
    packet->kernel_object = kernel;
    packet->kernarg_address = args;
    packet->completion_signal = complete;
    // Demande des clôtures mémoire à portée système pour le passage CPU/GPU.
    uint16_t header = (HSA_PACKET_TYPE_KERNEL_DISPATCH << HSA_PACKET_HEADER_TYPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCACQUIRE_FENCE_SCOPE) |
                      (HSA_FENCE_SCOPE_SYSTEM << HSA_PACKET_HEADER_SCRELEASE_FENCE_SCOPE);
    // Publie le paquet avec un store release avant de notifier la file GPU.
    __atomic_store_n(&packet->header, header, __ATOMIC_RELEASE);
    hsa_signal_store_relaxed(queue->doorbell_signal, index);

    // Convertit les cinq secondes en ticks HSA pour borner l’attente du signal.
    uint64_t frequency;
    CHECK(hsa_system_get_info(HSA_SYSTEM_INFO_TIMESTAMP_FREQUENCY, &frequency));
    if (hsa_signal_wait_scacquire(complete, HSA_SIGNAL_CONDITION_EQ, 0,
                                  5 * frequency, HSA_WAIT_STATE_BLOCKED) != 0) {
        fputs("GPU dispatch timed out\n", stderr);
        return EXIT_FAILURE;
    }
    // Relit le marqueur après l’attente acquire, puis libère les ressources.
    int ok = 1;
    for (unsigned i = 0; i < 4; ++i) {
        uint32_t expected = i % 2 ? UINT32_C(0x11111111) : UINT32_C(0x22222222);
        printf("lane %u: 0x%08" PRIx32 "\n", i, args->value[i]);
        ok &= args->value[i] == expected;
    }
    CHECK(hsa_queue_destroy(queue));
    CHECK(hsa_signal_destroy(complete));
    CHECK(hsa_memory_free(args));
    CHECK(hsa_executable_destroy(executable));
    CHECK(hsa_code_object_reader_destroy(reader));
    fclose(object);
    CHECK(hsa_shut_down());
    return ok ? EXIT_SUCCESS : EXIT_FAILURE;
}
