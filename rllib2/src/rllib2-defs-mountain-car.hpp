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

#include <gdyn.hpp>
#include <random>
#include <rllib2.hpp>

namespace rl2 {
  namespace problem {
    namespace defs {
      namespace mountain_car {

	// This is the state space.
	using S = gdyn::problem::mountain_car::state;

	/** The action space is a enumerable version of gdyn::problem::mountain_car::acceleration */
	struct A_convertor {
	  constexpr static std::size_t size() { return 3; }
	  static gdyn::problem::mountain_car::acceleration to(rl2::enumerable::index index) {
	    switch(index.value) {
	    case 0:  return gdyn::problem::mountain_car::acceleration::Left;
	    case 1:  return gdyn::problem::mountain_car::acceleration::None;
	    default: return gdyn::problem::mountain_car::acceleration::Right;
	    }
	  }
	    
	  static rl2::enumerable::index from(const gdyn::problem::mountain_car::acceleration &d) {
	    return rl2::enumerable::index(static_cast<std::size_t>(d));
	  }
	};
	using A = rl2::enumerable::set<gdyn::problem::mountain_car::acceleration,
				       A_convertor::size(), A_convertor>;

	/** Let us set up the Gaussian RBF for states.
	 * Leverage on the fact that S is a struct with 2 **contiguous** attributes with type double
	 * to provide an iterator
	 */
	struct wrapper {
	  constexpr static std::size_t dim = 2;
	  const double *start;
	  const double *sentinel;
	  wrapper(const S &data)
	    : start(reinterpret_cast<const double *>(&data)),
	      sentinel(reinterpret_cast<const double *>(&data) + dim) {}
	  auto begin() const { return start; }
	  auto end() const { return sentinel; }
	};

	using gaussian_params_type = rl2::nuplet::from<double, wrapper::dim>;
	using rbf = rl2::functional::gaussian<gaussian_params_type, S, wrapper>;

      } // namespace moutain_car
    } // namespace defs
  } // namespace problem
} // namespace rl2
