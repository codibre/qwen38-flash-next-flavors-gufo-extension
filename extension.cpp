// The extension entry. Providers register per provider (gsq/provider.cpp);
// the Flash-Next runtime comes from the qwen38_flash_next dependency.
#include <gufo/ext/registry.hpp>

// Optional inject-layout policy (gsq/hc_window_ops_export.cpp): hands the
// host executor a replacement inject-row layout choice. Inert unless the
// slot sets GSQ_CANONICAL_PARTS.
extern void qwen38_flash_next_flavors_install_window_ops();

void qwen38_flash_next_flavors_register(gufo::ext::Registry& registry) {
  (void)registry;
  qwen38_flash_next_flavors_install_window_ops();
}
