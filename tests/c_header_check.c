/* Compiled as strict C99: proves the public header is valid C and that the ABI
 * types have the sizes the contract promises (fixed-width, no padding surprises). */
#include "ollm/ollm.h"

typedef char ollm_assert_status_is_int[(sizeof(ollm_status) == sizeof(int)) ? 1 : -1];
typedef char ollm_assert_load_opts[(sizeof(ollm_load_options) == 16) ? 1 : -1];
typedef char ollm_assert_ctx_opts[(sizeof(ollm_context_options) == 16) ? 1 : -1];
typedef char ollm_assert_info[(sizeof(ollm_model_info) == 48) ? 1 : -1];

int ollm_c_header_check(void) {
  ollm_model* m = 0;
  ollm_context* c = 0;
  (void)m;
  (void)c;
  return (int)OLLM_API_VERSION;
}
