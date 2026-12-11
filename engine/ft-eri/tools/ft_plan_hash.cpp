// Print the definition hash of plan files: `ft_plan_hash plan.json ...`.
// With --json also print the canonical bytes that are hashed.
#include "ft_eri/plan.hpp"

#include <cstring>
#include <iostream>

int main(int argc, char** argv) {
    bool show_json = false;
    int  status    = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--json") == 0) {
            show_json = true;
            continue;
        }
        try {
            std::string warning;
            const ft_eri::PlanData plan = ft_eri::load_plan(argv[i], &warning);
            std::cout << plan.definition_sha256 << "  " << argv[i] << '\n';
            if (show_json) {
                std::cout << ft_eri::canonical_definition_json(plan) << '\n';
            }
            if (!warning.empty()) {
                std::cerr << "warning: " << warning << '\n';
            }
        } catch (const std::exception& error) {
            std::cerr << argv[i] << ": " << error.what() << '\n';
            status = 1;
        }
    }
    return status;
}
