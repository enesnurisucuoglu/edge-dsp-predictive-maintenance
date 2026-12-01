/*
 * Standalone C99 Parity Verification Harness for Edge-DSP Model
 *
 * Reads CSV/whitespace-separated raw feature rows from stdin (or from a file
 * path passed as argv[1]) and prints for each row:
 *   <predicted_class>,<prob_0>,...,<prob_C-1>,<anomaly_score>,<is_anomaly>
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "edge_dsp_model.h"

static int parse_feature_row(const char *line, float *out_features, int expected_count) {
    const char *ptr = line;
    int count = 0;

    while (count < expected_count) {
        while (*ptr == ' ' || *ptr == '\t' || *ptr == ',' || *ptr == '\r' || *ptr == '\n') {
            ++ptr;
        }
        if (*ptr == '\0') {
            break;
        }
        char *endptr = NULL;
        float val = strtof(ptr, &endptr);
        if (endptr == ptr) {
            return -1;
        }
        out_features[count++] = val;
        ptr = endptr;
    }
    return count;
}

int main(int argc, char **argv) {
    FILE *fp = stdin;
    if (argc > 1) {
        fp = fopen(argv[1], "r");
        if (fp == NULL) {
            fprintf(stderr, "Failed to open input file: %s\n", argv[1]);
            return 1;
        }
    }

    char line[8192];
    float features[EDGE_DSP_NUM_FEATURES];
    float probs[EDGE_DSP_NUM_CLASSES];

    while (fgets(line, (int)sizeof(line), fp) != NULL) {
        int n_parsed = parse_feature_row(line, features, EDGE_DSP_NUM_FEATURES);
        if (n_parsed == 0) {
            continue;
        }
        if (n_parsed != EDGE_DSP_NUM_FEATURES) {
            fprintf(
                stderr,
                "Expected %d features per row, parsed %d\n",
                EDGE_DSP_NUM_FEATURES,
                n_parsed
            );
            if (fp != stdin) {
                fclose(fp);
            }
            return 2;
        }

        float anomaly_score = 0.0f;
        int pred_class = edge_dsp_predict(features, probs, &anomaly_score);
        int is_anom = edge_dsp_is_anomaly(anomaly_score) ? 1 : 0;

        printf("%d", pred_class);
        for (int k = 0; k < EDGE_DSP_NUM_CLASSES; ++k) {
            printf(",%.9g", (double)probs[k]);
        }
        printf(",%.9g,%d\n", (double)anomaly_score, is_anom);
    }

    if (fp != stdin) {
        fclose(fp);
    }
    return 0;
}
