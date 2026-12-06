library ieee;
use ieee.std_logic_1164.all;
use ieee.numeric_std.all;

entity ${layer_name} is
    port (
        clock, enable : in std_logic;
        x : in std_logic_vector(${data_width} - 1 downto 0);
        y : out std_logic_vector(${data_width} - 1 downto 0);
        x_address : out std_logic_vector(${x_addr_width} - 1 downto 0);
        y_address : in std_logic_vector(${y_addr_width} - 1 downto 0);
        done : out std_logic
    );
end entity;

architecture rtl of ${layer_name} is
    constant DATA_WIDTH : positive := ${data_width};
    constant FRAC_WIDTH : positive := ${frac_width};
    constant INPUT_SIZE : positive := ${input_size};
    constant HIDDEN_SIZE : positive := ${hidden_size};
    constant STEPS : positive := ${time_steps};
    constant SCALE : positive := 2 ** FRAC_WIDTH;
    constant LOW_VALUE : integer := -(2 ** (DATA_WIDTH - 1));
    constant HIGH_VALUE : integer := -LOW_VALUE - 1;
    constant SIGMOID_SLOPE : natural := ${sigmoid_slope};
    constant SIGMOID_INTERCEPT : natural := ${sigmoid_intercept};

    type input_weight_table is array (0 to 4 * HIDDEN_SIZE * INPUT_SIZE - 1) of integer;
    type hidden_weight_table is array (0 to 4 * HIDDEN_SIZE * HIDDEN_SIZE - 1) of integer;
    type bias_table is array (0 to 4 * HIDDEN_SIZE - 1) of integer;
    constant WEIGHTS_INPUT : input_weight_table := (${weights_input});
    constant WEIGHTS_HIDDEN : hidden_weight_table := (${weights_hidden});
    constant BIASES_INPUT : bias_table := (${biases_input});
    constant BIASES_HIDDEN : bias_table := (${biases_hidden});

    subtype word is signed(DATA_WIDTH - 1 downto 0);
    subtype wide_word is signed(2 * DATA_WIDTH - 1 downto 0);
    type hidden_vector is array (0 to HIDDEN_SIZE - 1) of word;
    type gate_vector is array (0 to 3) of word;
    signal hidden, cell, next_hidden, next_cell : hidden_vector;
    signal gates : gate_vector;
    type state_type is (
        seed_input, accumulate_input, seed_hidden, accumulate_hidden,
        activate, update_cell, commit_step, finished
    );
    signal state : state_type := seed_input;
    signal step : natural range 0 to STEPS - 1 := 0;
    signal unit : natural range 0 to HIDDEN_SIZE - 1 := 0;
    signal gate : natural range 0 to 3 := 0;
    signal input_index : natural range 0 to INPUT_SIZE - 1 := 0;
    signal hidden_index : natural range 0 to HIDDEN_SIZE - 1 := 0;
    signal accumulator : wide_word := (others => '0');
    signal projection_input, projection_hidden : word := (others => '0');

    function round_projection(value : wide_word) return word is
        variable rounded : wide_word;
        variable narrowed : word;
    begin
        rounded := value + SCALE / 2;
        narrowed := rounded(DATA_WIDTH + FRAC_WIDTH - 1 downto FRAC_WIDTH);
        if rounded >= 0 and narrowed < 0 then
            narrowed := ('0', others => '1');
        elsif rounded < 0 and narrowed >= 0 then
            narrowed := ('1', others => '0');
        end if;
        return narrowed;
    end function;

    function saturating_word(value : integer) return word is
    begin
        return to_signed(minimum(HIGH_VALUE, maximum(LOW_VALUE, value)), DATA_WIDTH);
    end function;

    function product(left, right : word) return word is
    begin
        return saturating_word(to_integer(left * right) / SCALE);
    end function;

    function hard_tanh(value : word) return word is
    begin
        return to_signed(minimum(SCALE, maximum(-SCALE, to_integer(value))), DATA_WIDTH);
    end function;

    function hard_sigmoid(value : word) return word is
        variable raw : integer := to_integer(value);
    begin
        if raw <= -3 * SCALE then
            return to_signed(0, DATA_WIDTH);
        elsif raw >= 3 * SCALE then
            return to_signed(SCALE, DATA_WIDTH);
        end if;
        return to_signed((raw * SIGMOID_SLOPE) / SCALE + SIGMOID_INTERCEPT, DATA_WIDTH);
    end function;
begin
    -- Each timestep occupies a contiguous input-width span.
    x_address <= std_logic_vector(to_unsigned(step * INPUT_SIZE + input_index, x_address'length));
    done <= '1' when state = finished else '0';

    process (clock, enable)
        variable weight : word;
        variable sum : wide_word;
        variable row : natural;
        variable logit, new_cell : word;
    begin
        if enable = '0' then
            state <= seed_input;
            step <= 0;
            unit <= 0;
            gate <= 0;
            input_index <= 0;
            hidden_index <= 0;
            hidden <= (others => (others => '0'));
            cell <= (others => (others => '0'));
            next_hidden <= (others => (others => '0'));
            next_cell <= (others => (others => '0'));
            gates <= (others => (others => '0'));
            accumulator <= (others => '0');
            projection_input <= (others => '0');
            projection_hidden <= (others => '0');
        elsif rising_edge(clock) then
            row := gate * HIDDEN_SIZE + unit;
            case state is
                when seed_input =>
                    accumulator <= shift_left(to_signed(BIASES_INPUT(row), accumulator'length), FRAC_WIDTH);
                    state <= accumulate_input;

                when accumulate_input =>
                    weight := to_signed(WEIGHTS_INPUT(row * INPUT_SIZE + input_index), DATA_WIDTH);
                    sum := accumulator + signed(x) * weight;
                    accumulator <= sum;
                    if input_index = INPUT_SIZE - 1 then
                        input_index <= 0;
                        projection_input <= round_projection(sum);
                        state <= seed_hidden;
                    else
                        input_index <= input_index + 1;
                    end if;

                when seed_hidden =>
                    accumulator <= shift_left(to_signed(BIASES_HIDDEN(row), accumulator'length), FRAC_WIDTH);
                    state <= accumulate_hidden;

                when accumulate_hidden =>
                    weight := to_signed(WEIGHTS_HIDDEN(row * HIDDEN_SIZE + hidden_index), DATA_WIDTH);
                    sum := accumulator + hidden(hidden_index) * weight;
                    accumulator <= sum;
                    if hidden_index = HIDDEN_SIZE - 1 then
                        hidden_index <= 0;
                        projection_hidden <= round_projection(sum);
                        state <= activate;
                    else
                        hidden_index <= hidden_index + 1;
                    end if;

                when activate =>
                    logit := saturating_word(to_integer(projection_input) + to_integer(projection_hidden));
                    if gate = 2 then
                        gates(gate) <= hard_tanh(logit);
                    else
                        gates(gate) <= hard_sigmoid(logit);
                    end if;
                    if gate = 3 then
                        gate <= 0;
                        state <= update_cell;
                    else
                        gate <= gate + 1;
                        state <= seed_input;
                    end if;

                when update_cell =>
                    new_cell := saturating_word(
                        to_integer(product(gates(1), cell(unit))) + to_integer(product(gates(0), gates(2)))
                    );
                    next_cell(unit) <= new_cell;
                    next_hidden(unit) <= product(gates(3), hard_tanh(new_cell));
                    if unit = HIDDEN_SIZE - 1 then
                        unit <= 0;
                        state <= commit_step;
                    else
                        unit <= unit + 1;
                        state <= seed_input;
                    end if;

                when commit_step =>
                    hidden <= next_hidden;
                    cell <= next_cell;
                    if step = STEPS - 1 then
                        state <= finished;
                    else
                        step <= step + 1;
                        state <= seed_input;
                    end if;

                when finished =>
                    null;
            end case;
        end if;
    end process;

    process (clock)
        variable address : natural;
    begin
        if falling_edge(clock) then
            address := to_integer(unsigned(y_address));
            if address < HIDDEN_SIZE then
                y <= std_logic_vector(hidden(address));
            else
                y <= (others => '0');
            end if;
        end if;
    end process;
end architecture;
