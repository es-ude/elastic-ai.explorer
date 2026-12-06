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
    constant CHANNELS_IN : positive := ${in_channels};
    constant CHANNELS_OUT : positive := ${out_channels};
    constant LENGTH_IN : positive := ${signal_length};
    constant KERNEL : positive := ${kernel_size};
    constant LENGTH_OUT : positive := LENGTH_IN - KERNEL + 1;
    constant WEIGHTS_PER_CHANNEL : positive := CHANNELS_IN * KERNEL;
    constant OUTPUTS : positive := CHANNELS_OUT * LENGTH_OUT;
    type weight_table is array (0 to CHANNELS_OUT * WEIGHTS_PER_CHANNEL - 1) of integer;
    type bias_table is array (0 to CHANNELS_OUT - 1) of integer;
    constant WEIGHTS : weight_table := (${weights});
    constant BIASES : bias_table := (${biases});

    subtype word is signed(DATA_WIDTH - 1 downto 0);
    subtype wide_word is signed(2 * DATA_WIDTH - 1 downto 0);
    type output_buffer is array (0 to OUTPUTS - 1) of word;
    signal data : output_buffer;
    type state_type is (seed_bias, accumulate, finished);
    signal state : state_type := seed_bias;
    signal output_channel : natural range 0 to CHANNELS_OUT - 1 := 0;
    signal position : natural range 0 to LENGTH_OUT - 1 := 0;
    -- Advance channel-major addresses with counters so indexing needs no DSP.
    signal input_base : natural range 0 to (CHANNELS_IN - 1) * LENGTH_IN := 0;
    signal weight_base : natural range 0 to (CHANNELS_OUT - 1) * WEIGHTS_PER_CHANNEL := 0;
    signal weight_index : natural range WEIGHTS'range := 0;
    signal output_index : natural range data'range := 0;
    signal tap : natural range 0 to KERNEL - 1 := 0;
    signal accumulator : wide_word := (others => '0');

    function cut_down(value : wide_word) return word is
        variable narrowed : word;
    begin
        -- Match the fixed-point dense path's rounding and overflow behavior.
        narrowed := value(DATA_WIDTH + FRAC_WIDTH - 1 downto FRAC_WIDTH);
        if narrowed < 0 and value(FRAC_WIDTH - 1 downto 0) /= 0 then
            narrowed := narrowed + 1;
        end if;
        if value > 0 and narrowed < 0 then
            narrowed := ('0', others => '1');
        elsif value < 0 and narrowed > 0 then
            narrowed := ('1', others => '0');
        end if;
        return narrowed;
    end function;
begin
    -- Channel-major addresses agree with the PyTorch flatten order.
    x_address <= std_logic_vector(to_unsigned(
        input_base + position + tap, x_address'length
    ));
    done <= '1' when state = finished else '0';

    process (clock, enable)
        variable weight : word;
        variable next_accumulator : wide_word;
    begin
        if enable = '0' then
            state <= seed_bias;
            output_channel <= 0;
            position <= 0;
            input_base <= 0;
            weight_base <= 0;
            weight_index <= 0;
            output_index <= 0;
            tap <= 0;
            accumulator <= (others => '0');
        elsif rising_edge(clock) then
            case state is
                when seed_bias =>
                    weight_index <= weight_base;
                    accumulator <= shift_left(to_signed(BIASES(output_channel), accumulator'length), FRAC_WIDTH);
                    state <= accumulate;

                when accumulate =>
                    weight := to_signed(WEIGHTS(weight_index), DATA_WIDTH);
                    next_accumulator := accumulator + signed(x) * weight;
                    accumulator <= next_accumulator;
                    if tap < KERNEL - 1 then
                        tap <= tap + 1;
                        weight_index <= weight_index + 1;
                    else
                        tap <= 0;
                        if input_base < (CHANNELS_IN - 1) * LENGTH_IN then
                            input_base <= input_base + LENGTH_IN;
                            weight_index <= weight_index + 1;
                        else
                            input_base <= 0;
                            data(output_index) <= cut_down(next_accumulator);
                            state <= seed_bias;
                            if position < LENGTH_OUT - 1 then
                                position <= position + 1;
                                output_index <= output_index + 1;
                            else
                                position <= 0;
                                if output_channel < CHANNELS_OUT - 1 then
                                    output_channel <= output_channel + 1;
                                    weight_base <= weight_base + WEIGHTS_PER_CHANNEL;
                                    output_index <= output_index + 1;
                                else
                                    state <= finished;
                                end if;
                            end if;
                        end if;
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
            if address < OUTPUTS then
                y <= std_logic_vector(data(address));
            else
                y <= (others => '0');
            end if;
        end if;
    end process;
end architecture;
