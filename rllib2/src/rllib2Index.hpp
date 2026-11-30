/*

Copyright 2024 Herve FREZZA-BUET, Alain DUTECH

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

*/

#pragma once

#include <iostream>

namespace rl2 {
  namespace enumerable {
    /**
     * @short This is the type for index values
     */
    struct index {
      std::size_t value;

      index() : value(0) {}
      index(const index&) = default;
      index& operator=(const index&) = default;

      explicit index(std::size_t value) : value(value) {}
      operator std::size_t () const {return value;}
      index& operator++() {value++; return *this;}
      index operator++(int) {index temp = *this; ++*this; return temp;}

      auto operator<=>(const index&) const = default;
      
    };

    inline std::ostream& operator<<(std::ostream& os, index  idx) {return os << idx.value;}
    inline std::istream& operator>>(std::istream& is, index& idx) {return is >> idx.value;}
  }
}
